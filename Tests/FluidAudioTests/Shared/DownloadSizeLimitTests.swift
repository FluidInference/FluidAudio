import Foundation
import XCTest

@testable import FluidAudio

/// `DownloadConfig.maxFileBytes` and `maxTotalBytes` (#1255): a listing over a limit fails before
/// anything is fetched, and a transfer that passes its limit stops, leaves no file behind and is
/// not retried. Uses the stub transport of `SubdirectoryDownloadTests`.
final class DownloadSizeLimitTests: XCTestCase {

    private var workDir: URL!

    override func setUpWithError() throws {
        workDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DownloadSizeLimit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)
        TreeStubURLProtocol.reset()
    }

    override func tearDownWithError() throws {
        TreeStubURLProtocol.reset()
        try? FileManager.default.removeItem(at: workDir)
    }

    private var stubConfiguration: URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [TreeStubURLProtocol.self]
        return config
    }

    private let packFiles = ["pack/a.bin", "pack/b.bin", "pack/c.bin"]

    /// Three files under `pack/`, listed at `listedSize` (no size when `nil`), whose bodies are
    /// `bodySize` bytes.
    private func stubPack(listedSize: Int?, bodySize: Int) {
        TreeStubURLProtocol.trees = [
            "pack": packFiles.map { path in
                var item: [String: Any] = ["path": path, "type": "file"]
                if let listedSize { item["size"] = listedSize }
                return item
            }
        ]
        TreeStubURLProtocol.fileBody = Data(repeating: 0x78, count: bodySize)
    }

    private func downloadPack(_ config: DownloadConfig) async throws {
        try await ModelHub.download(
            .vad, subdirectory: "pack", to: workDir, config: config, configuration: stubConfiguration)
    }

    /// The `reason` of the `sizeLimitExceeded` error `operation` throws.
    private func refusal(
        file: StaticString = #filePath, line: UInt = #line, _ operation: () async throws -> Void
    ) async -> String? {
        do {
            try await operation()
            XCTFail("expected DownloadError.sizeLimitExceeded", file: file, line: line)
        } catch DownloadError.sizeLimitExceeded(_, let reason) {
            return reason
        } catch {
            XCTFail("expected DownloadError.sizeLimitExceeded, got \(error)", file: file, line: line)
        }
        return nil
    }

    /// No pack file, finished or partial, is on disk.
    private func assertNothingWritten(file: StaticString = #filePath, line: UInt = #line) {
        for path in packFiles {
            let url = workDir.appendingPathComponent(path)
            XCTAssertFalse(FileManager.default.fileExists(atPath: url.path), path, file: file, line: line)
            XCTAssertFalse(
                FileManager.default.fileExists(atPath: url.appendingPathExtension("partial").path), path, file: file,
                line: line)
        }
    }

    // MARK: - The listing

    func testAListedFileOverTheFileLimitFailsBeforeAnyFetch() async throws {
        stubPack(listedSize: 32, bodySize: 32)
        let reason = await refusal { try await downloadPack(DownloadConfig(maxFileBytes: 31)) }
        XCTAssertEqual(reason, "listed at 32 bytes, over maxFileBytes (31)")
        XCTAssertEqual(TreeStubURLProtocol.fileRequestCount, 0)
        assertNothingWritten()
    }

    func testListedFilesOverTheTotalLimitFailBeforeAnyFetch() async throws {
        stubPack(listedSize: 32, bodySize: 32)
        let reason = await refusal { try await downloadPack(DownloadConfig(maxTotalBytes: 95)) }
        XCTAssertEqual(reason, "listed files add up to 96 bytes, over maxTotalBytes (95)")
        XCTAssertEqual(TreeStubURLProtocol.fileRequestCount, 0)
        assertNothingWritten()
    }

    func testAFileListedWithoutASizeFailsTheTotalLimitBeforeAnyFetch() async throws {
        stubPack(listedSize: nil, bodySize: 32)
        let reason = await refusal { try await downloadPack(DownloadConfig(maxTotalBytes: 1 << 20)) }
        XCTAssertEqual(reason, "listed without a size, so maxTotalBytes (1048576) can't be checked")
        XCTAssertEqual(TreeStubURLProtocol.fileRequestCount, 0)
    }

    func testARepoDownloadChecksItsListingToo() async throws {
        let model = ModelNames.VAD.sileroVadFile
        TreeStubURLProtocol.trees = [
            "": [["path": model, "type": "directory"]],
            model: [
                ["path": "\(model)/coremldata.bin", "type": "file", "size": 10],
                ["path": "\(model)/weights/weight.bin", "type": "file", "size": 20],
            ],
        ]
        TreeStubURLProtocol.fileBody = Data(repeating: 0x78, count: 10)
        let reason = await refusal {
            try await ModelHub.download(
                .vad, to: workDir, config: DownloadConfig(maxTotalBytes: 29), configuration: stubConfiguration)
        }
        XCTAssertEqual(reason, "listed files add up to 30 bytes, over maxTotalBytes (29)")
        XCTAssertEqual(TreeStubURLProtocol.fileRequestCount, 0)
    }

    func testFilesWithinBothLimitsDownload() async throws {
        stubPack(listedSize: 32, bodySize: 32)
        try await downloadPack(DownloadConfig(maxFileBytes: 32, maxTotalBytes: 96))
        for path in packFiles {
            XCTAssertEqual(try Data(contentsOf: workDir.appendingPathComponent(path)).count, 32, path)
        }
    }

    // MARK: - The transfer

    /// A server that sends more than it listed is stopped at the response, once.
    func testABodyLargerThanItsListedSizeIsRefusedOnce() async throws {
        stubPack(listedSize: 32, bodySize: 64)
        let reason = await refusal {
            try await downloadPack(DownloadConfig(maxConcurrentFiles: 1, maxTotalBytes: 1 << 20))
        }
        XCTAssertEqual(reason, "the response announced 64 bytes, over the 32-byte limit for this file")
        XCTAssertEqual(TreeStubURLProtocol.fileRequestCount, 1, "a size refusal is not retried")
        assertNothingWritten()
    }

    /// Without a listed or announced size, the bytes themselves are counted.
    func testAnUnannouncedBodyStopsAtTheFileLimit() async throws {
        stubPack(listedSize: nil, bodySize: 64)
        TreeStubURLProtocol.omitsContentLength = true
        let reason = await refusal {
            try await downloadPack(DownloadConfig(maxConcurrentFiles: 1, maxFileBytes: 48))
        }
        XCTAssertEqual(reason, "64 bytes arrived, over the 48-byte limit for this file")
        XCTAssertEqual(TreeStubURLProtocol.fileRequestCount, 1, "a size refusal is not retried")
        assertNothingWritten()
    }

    func testASizeRefusalIsNotRetryable() {
        XCTAssertFalse(RetryPolicy.isRetryable(DownloadError.sizeLimitExceeded(path: "a.bin", reason: "too big")))
    }

    func testNoLimitMeansNoTransferLimit() {
        XCTAssertNil(DownloadConfig().transferLimit(listedSize: 32))
        XCTAssertEqual(DownloadConfig(maxFileBytes: 48).transferLimit(listedSize: -1), 48)
        XCTAssertEqual(DownloadConfig(maxFileBytes: 48).transferLimit(listedSize: 32), 32)
        XCTAssertEqual(DownloadConfig(maxTotalBytes: 40).transferLimit(listedSize: 64), 40)
    }
}
