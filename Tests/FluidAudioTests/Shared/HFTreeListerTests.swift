import Foundation
import XCTest

@testable import FluidAudio

/// Unit tests for the unified tree lister (#765 Wave 3): recursive walking,
/// include-based pruning, Link-header pagination (confirmed against the live
/// HF API in Wave 0), and typed errors for rate-limit/HTML/malformed pages.
final class HFTreeListerTests: XCTestCase {

    private static let repo = "FluidInference/test-repo"

    /// Canned fetch: pages keyed by absolute URL; records request order.
    private final class PageServer {
        private var pages: [String: (Data, HTTPURLResponse)] = [:]
        private(set) var requested: [String] = []

        func addPage(
            url: String, items: [[String: Any]], status: Int = 200, nextPage: String? = nil
        ) throws {
            var headers: [String: String] = [:]
            if let nextPage {
                headers["Link"] = "<\(nextPage)>; rel=\"next\""
            }
            let response = HTTPURLResponse(
                url: URL(string: url)!, statusCode: status, httpVersion: "HTTP/1.1",
                headerFields: headers)!
            pages[url] = (try JSONSerialization.data(withJSONObject: items), response)
        }

        func addRawPage(url: String, body: Data, status: Int = 200) {
            let response = HTTPURLResponse(
                url: URL(string: url)!, statusCode: status, httpVersion: "HTTP/1.1",
                headerFields: [:])!
            pages[url] = (body, response)
        }

        var fetch: HFTreeLister.Fetch {
            { url in
                self.requested.append(url.absoluteString)
                guard let page = self.pages[url.absoluteString] else {
                    throw DownloadError.invalidResponse
                }
                return page
            }
        }
    }

    private func treeURL(_ path: String = "") -> String {
        let apiPath = path.isEmpty ? "tree/main" : "tree/main/\(path)"
        // Mirrors ModelRegistry.apiModels(repo, apiPath)
        return (try! ModelRegistry.apiModels(Self.repo, apiPath)).absoluteString
    }

    private func treeURL(revision: String, path: String = "") -> String {
        let apiPath = path.isEmpty ? "tree/\(revision)" : "tree/\(revision)/\(path)"
        return (try! ModelRegistry.apiModels(Self.repo, apiPath)).absoluteString
    }

    // MARK: - Walking + pruning

    func testParsesContentIDsWithoutFallingBackToLFSPointerOID() async throws {
        let server = PageServer()
        let sha256 = String(repeating: "a", count: 64)
        let blobSHA1 = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        try server.addPage(
            url: treeURL(),
            items: [
                ["path": "weight.bin", "type": "file", "size": 5, "oid": blobSHA1, "lfs": ["oid": sha256]],
                ["path": "empty.json", "type": "file", "size": 0, "oid": blobSHA1],
                ["path": "missing-lfs.bin", "type": "file", "oid": blobSHA1, "lfs": ["size": 5]],
                ["path": "malformed-lfs.bin", "type": "file", "oid": blobSHA1, "lfs": "invalid"],
                ["path": "missing-id.json", "type": "file"],
            ])

        let files = try await HFTreeLister.listTree(
            repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)

        XCTAssertEqual(
            files,
            [
                RemoteFile(path: "weight.bin", size: 5, contentID: .lfsSHA256(sha256)),
                RemoteFile(path: "empty.json", size: 0, contentID: .gitBlobSHA1(blobSHA1)),
                RemoteFile(path: "missing-lfs.bin", size: -1),
                RemoteFile(path: "malformed-lfs.bin", size: -1),
                RemoteFile(path: "missing-id.json", size: -1),
            ])
    }

    func testRefusesListedPathsOutsideTheModelFolder() async throws {
        for unsafe in ["../outside.bin", "/tmp/absolute.bin", "models/../../outside.bin", "models//x.bin", "./x.bin"] {
            for type in ["file", "directory"] {
                let server = PageServer()
                try server.addPage(
                    url: treeURL(),
                    items: [
                        ["path": "config.json", "type": "file", "size": 2],
                        ["path": unsafe, "type": type, "size": 5],
                    ])
                do {
                    _ = try await HFTreeLister.listTree(
                        repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)
                    XCTFail("\(type) \(unsafe) should be refused")
                } catch DownloadError.invalidArtifact(let path, _) {
                    XCTAssertEqual(path, unsafe)
                }
            }
        }
    }

    func testContainedRelativePaths() {
        for safe in ["config.json", "Encoder.mlmodelc/weights/weight.bin", "a..b/c.bin", "v1.2/x"] {
            XCTAssertTrue(HFTreeLister.isContainedRelativePath(safe), safe)
        }
        for unsafe in ["", "/x", "..", "../x", "a/../x", "a/..", "a//b", "a/./b", "a/"] {
            XCTAssertFalse(HFTreeLister.isContainedRelativePath(unsafe), unsafe)
        }
    }

    func testRecursiveWalkWithPruningAndFileExclusion() async throws {
        let server = PageServer()
        try server.addPage(
            url: treeURL(),
            items: [
                ["path": "keep.mlmodelc", "type": "directory"],
                ["path": "prune.mlmodelc", "type": "directory"],
                ["path": "root.json", "type": "file", "size": 7],
                ["path": "excluded.txt", "type": "file", "size": 9],
            ])
        try server.addPage(
            url: treeURL("keep.mlmodelc"),
            items: [
                ["path": "keep.mlmodelc/coremldata.bin", "type": "file", "size": 42],
                ["path": "keep.mlmodelc/weights", "type": "directory"],
            ])
        try server.addPage(
            url: treeURL("keep.mlmodelc/weights"),
            items: [["path": "keep.mlmodelc/weights/weight.bin", "type": "file"]])

        let files = try await HFTreeLister.listTree(
            repoRemotePath: Self.repo,
            include: { path, isDirectory in
                if isDirectory { return path != "prune.mlmodelc" }
                return path != "excluded.txt"
            },
            fetch: server.fetch
        )

        XCTAssertEqual(
            files,
            [
                RemoteFile(path: "keep.mlmodelc/coremldata.bin", size: 42),
                // Size defaults to -1 when the API omits it.
                RemoteFile(path: "keep.mlmodelc/weights/weight.bin", size: -1),
                RemoteFile(path: "root.json", size: 7),
            ])
        XCTAssertFalse(
            server.requested.contains(treeURL("prune.mlmodelc")),
            "a pruned directory must not be fetched at all")
    }

    func testWalkUsesImmutableRevisionRecursively() async throws {
        let revision = "df2625ac79a7ac6b65ad868fee6d80f320da4232"
        let server = PageServer()
        try server.addPage(
            url: treeURL(revision: revision),
            items: [["path": "model.mlmodelc", "type": "directory"]]
        )
        try server.addPage(
            url: treeURL(revision: revision, path: "model.mlmodelc"),
            items: [["path": "model.mlmodelc/model.mil", "type": "file", "size": 42]]
        )

        let files = try await HFTreeLister.listTree(
            repoRemotePath: Self.repo,
            revision: revision,
            include: { _, _ in true },
            fetch: server.fetch
        )

        XCTAssertEqual(files, [RemoteFile(path: "model.mlmodelc/model.mil", size: 42)])
        XCTAssertEqual(
            server.requested,
            [
                treeURL(revision: revision),
                treeURL(revision: revision, path: "model.mlmodelc"),
            ]
        )
    }

    // MARK: - Pagination

    func testFollowsLinkCursorAcrossPagesWithinADirectory() async throws {
        let server = PageServer()
        let cursorURL = treeURL() + "?cursor=abc123&limit=2"
        try server.addPage(
            url: treeURL(),
            items: [
                ["path": "a.bin", "type": "file", "size": 1],
                ["path": "sub", "type": "directory"],
            ],
            nextPage: cursorURL)
        try server.addPage(
            url: cursorURL,
            items: [["path": "z.bin", "type": "file", "size": 3]])
        try server.addPage(
            url: treeURL("sub"),
            items: [["path": "sub/b.bin", "type": "file", "size": 2]])

        let files = try await HFTreeLister.listTree(
            repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)

        XCTAssertEqual(
            files,
            [
                RemoteFile(path: "a.bin", size: 1),
                RemoteFile(path: "sub/b.bin", size: 2),
                RemoteFile(path: "z.bin", size: 3),
            ],
            "page-2 entries must be walked; pre-pagination listers silently dropped them")
        XCTAssertEqual(server.requested.last, cursorURL)
    }

    func testNextPageURLParsesLinkHeaderShapes() {
        func next(_ link: String?) -> String? {
            var headers: [String: String] = [:]
            if let link { headers["Link"] = link }
            let response = HTTPURLResponse(
                url: URL(string: "https://example.test")!, statusCode: 200,
                httpVersion: "HTTP/1.1", headerFields: headers)!
            return HFClient.nextPageURL(from: response)?.absoluteString
        }

        XCTAssertNil(next(nil))
        XCTAssertEqual(next("<https://hf.co/api/x?cursor=abc>; rel=\"next\""), "https://hf.co/api/x?cursor=abc")
        XCTAssertEqual(
            next("<https://hf.co/first>; rel=\"first\", <https://hf.co/n>; rel=\"next\""),
            "https://hf.co/n")
        XCTAssertNil(next("<https://hf.co/p>; rel=\"prev\""))
        // RFC 8288 shapes a naive split breaks on:
        XCTAssertEqual(
            next("<https://hf.co/x?cursor=a,b;c=d>; rel=\"next\""),
            "https://hf.co/x?cursor=a,b;c=d",
            "commas/semicolons are legal inside the <target>")
        XCTAssertEqual(next("<https://hf.co/n>; rel=next"), "https://hf.co/n", "unquoted rel token")
        XCTAssertEqual(
            next("<https://hf.co/n>; rel=\"next last\""), "https://hf.co/n", "multi-value rel")
        XCTAssertNil(next("<https://hf.co/n>; rel=\"nexterior\""), "no substring false-positives")
    }

    func testPaginationCursorCycleTerminates() async throws {
        let server = PageServer()
        // Server echoes the SAME page URL as its own next cursor.
        try server.addPage(
            url: treeURL(),
            items: [["path": "a.bin", "type": "file", "size": 1]],
            nextPage: treeURL())

        let files = try await HFTreeLister.listTree(
            repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)

        XCTAssertEqual(files, [RemoteFile(path: "a.bin", size: 1)])
        XCTAssertEqual(server.requested.count, 1, "a repeating cursor must not refetch forever")
    }

    // MARK: - Pagination through the real fetch path

    /// End-to-end: ModelHub.download → configuration seam → HFTreeLister.fetch →
    /// URLSession → Link cursor. The unit tests above bypass the session via
    /// an injected Fetch; this pins the production wiring.
    func testDownloadRepoFollowsPaginationThroughRealFetchPath() async throws {
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lister-e2e-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workDir) }
        LinkedTreeStubURLProtocol.reset()

        let model = ModelNames.VAD.sileroVadFile
        let root = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let cursor = root + "?cursor=page2"
        let modelDir = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main/\(model)")
            .absoluteString

        LinkedTreeStubURLProtocol.addJSONPage(
            url: root,
            items: [["path": model, "type": "directory"]],
            linkNext: cursor)
        LinkedTreeStubURLProtocol.addJSONPage(
            url: cursor,
            items: [["path": "config.json", "type": "file", "size": 10]])
        LinkedTreeStubURLProtocol.addJSONPage(
            url: modelDir,
            items: [["path": "\(model)/coremldata.bin", "type": "file", "size": 10]])
        LinkedTreeStubURLProtocol.fileBody = Data(String(repeating: "x", count: 10).utf8)

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [LinkedTreeStubURLProtocol.self]
        try await ModelHub.download(.vad, to: workDir, configuration: config)

        let repoPath = workDir.appendingPathComponent(Repo.vad.folderName)
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: repoPath.appendingPathComponent("config.json").path),
            "the page-2 file must arrive through the real session-backed fetch")
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: repoPath.appendingPathComponent("\(model)/coremldata.bin").path))
    }

    /// A repo download replaces a cached file whose size is not the published one and
    /// keeps one that matches (issue #1147: an older download left a `weight.bin` 9 MB
    /// longer than published, and nothing ever fetched it again).
    func testDownloadRepoReplacesACachedFileOfTheWrongSize() async throws {
        let workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("size-repair-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: workDir) }
        LinkedTreeStubURLProtocol.reset()

        let model = ModelNames.VAD.sileroVadFile
        let root = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main").absoluteString
        let modelDir = try ModelRegistry.apiModels(Repo.vad.remotePath, "tree/main/\(model)")
            .absoluteString
        LinkedTreeStubURLProtocol.addJSONPage(
            url: root,
            items: [
                ["path": model, "type": "directory"],
                ["path": "config.json", "type": "file", "size": 10],
                ["path": "tokenizer.json", "type": "file", "size": 10],
            ])
        LinkedTreeStubURLProtocol.addJSONPage(
            url: modelDir,
            items: [["path": "\(model)/coremldata.bin", "type": "file", "size": 10]])
        LinkedTreeStubURLProtocol.fileBody = Data(String(repeating: "x", count: 10).utf8)

        let repoPath = workDir.appendingPathComponent(Repo.vad.folderName)
        let oversized = repoPath.appendingPathComponent("\(model)/coremldata.bin")
        let matching = repoPath.appendingPathComponent("config.json")
        try FileManager.default.createDirectory(
            at: oversized.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(String(repeating: "y", count: 19).utf8).write(to: oversized)
        try Data(String(repeating: "z", count: 10).utf8).write(to: matching)
        // A link counts by its target, so a link to a file of the published size stays.
        let linkTarget = workDir.appendingPathComponent("blobs/tokenizer")
        try FileManager.default.createDirectory(
            at: linkTarget.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(String(repeating: "q", count: 10).utf8).write(to: linkTarget)
        let link = repoPath.appendingPathComponent("tokenizer.json")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: linkTarget)

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [LinkedTreeStubURLProtocol.self]
        try await ModelHub.download(.vad, to: workDir, configuration: config)

        XCTAssertEqual(try Data(contentsOf: oversized), Data(String(repeating: "x", count: 10).utf8))
        XCTAssertEqual(try Data(contentsOf: matching), Data(String(repeating: "z", count: 10).utf8))
        XCTAssertEqual(
            try FileManager.default.destinationOfSymbolicLink(atPath: link.path), linkTarget.path)
        XCTAssertEqual(try Data(contentsOf: linkTarget), Data(String(repeating: "q", count: 10).utf8))
    }

    // MARK: - Typed errors

    func testRateLimitedPageThrowsTypedError() async throws {
        let server = PageServer()
        try server.addPage(url: treeURL(), items: [], status: 429)

        do {
            _ = try await HFTreeLister.listTree(
                repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)
            XCTFail("expected rateLimited")
        } catch DownloadError.rateLimited(let statusCode, _) {
            XCTAssertEqual(statusCode, 429)
        }
    }

    func testHTMLErrorPageThrowsTypedError() async throws {
        let server = PageServer()
        server.addRawPage(url: treeURL(), body: Data("<!DOCTYPE html><html>err</html>".utf8))

        do {
            _ = try await HFTreeLister.listTree(
                repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)
            XCTFail("expected htmlErrorResponse")
        } catch DownloadError.htmlErrorResponse {
            // expected
        }
    }

    func testMalformedJSONThrowsInvalidResponse() async throws {
        let server = PageServer()
        server.addRawPage(url: treeURL(), body: Data("{\"not\": \"an array\"}".utf8))

        do {
            _ = try await HFTreeLister.listTree(
                repoRemotePath: Self.repo, include: { _, _ in true }, fetch: server.fetch)
            XCTFail("expected invalidResponse")
        } catch DownloadError.invalidResponse {
            // expected
        }
    }
}

// MARK: - Link-capable URLProtocol stub

/// Like `TreeStubURLProtocol` but with per-URL responses that can carry a
/// `Link` pagination header — the piece the Wave 1 stub can't express, needed
/// to test pagination through the real session-backed fetch path.
final class LinkedTreeStubURLProtocol: URLProtocol {

    private static let lock = NSLock()
    nonisolated(unsafe) private static var pages: [String: (data: Data, headers: [String: String])] = [:]
    nonisolated(unsafe) private static var _fileBody = Data()

    static var fileBody: Data {
        get {
            lock.lock()
            defer { lock.unlock() }
            return _fileBody
        }
        set {
            lock.lock()
            defer { lock.unlock() }
            _fileBody = newValue
        }
    }

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        pages = [:]
        _fileBody = Data()
    }

    static func addJSONPage(url: String, items: [[String: Any]], linkNext: String? = nil) {
        guard let data = try? JSONSerialization.data(withJSONObject: items) else { return }
        var headers: [String: String] = [:]
        if let linkNext {
            headers["Link"] = "<\(linkNext)>; rel=\"next\""
        }
        lock.lock()
        defer { lock.unlock() }
        pages[url] = (data, headers)
    }

    private static func page(for url: String) -> (data: Data, headers: [String: String])? {
        lock.lock()
        defer { lock.unlock() }
        return pages[url]
    }

    override static func canInit(with request: URLRequest) -> Bool { true }
    override static func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }

        let payload: Data
        var headers: [String: String] = [:]
        if let page = Self.page(for: url.absoluteString) {
            payload = page.data
            headers = page.headers
        } else if url.path.contains("/resolve/main/") {
            payload = Self.fileBody
        } else {
            payload = Data("[]".utf8)
        }
        headers["Content-Length"] = String(payload.count)

        let response = HTTPURLResponse(
            url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: payload)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
