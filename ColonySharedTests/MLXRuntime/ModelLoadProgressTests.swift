import Foundation
import Testing
@testable import ColonyMac

struct ModelLoadProgressTests {
    @Test func clampsInvalidProgressValuesToProtocolRange() {
        let negative = ModelLoadProgress(fraction: -0.5, completedBytes: -10, totalBytes: -20)
        #expect(negative.fraction == 0)
        #expect(negative.completedBytes == 0)
        #expect(negative.totalBytes == 0)

        let overflowing = ModelLoadProgress(fraction: 1.75, completedBytes: 512, totalBytes: 256)
        #expect(overflowing.fraction == 1)
        #expect(overflowing.completedBytes == 512)
        #expect(overflowing.totalBytes == 256)
    }

    @Test func convertsFoundationProgressWithoutDroppingByteCounts() {
        let progress = Progress(totalUnitCount: 1_024)
        progress.completedUnitCount = 256

        let loadProgress = ModelLoadProgress(progress)

        #expect(loadProgress.fraction == 0.25)
        #expect(loadProgress.completedBytes == 256)
        #expect(loadProgress.totalBytes == 1_024)
    }

    @Test func storesSessionDownloadBytesSeparatelyFromTotalProgress() {
        let progress = Progress(totalUnitCount: 1_024)
        progress.completedUnitCount = 768

        DownloadProgressUserInfo.setReceivedBytesThisSession(128, on: progress)

        #expect(DownloadProgressUserInfo.receivedBytesThisSession(from: progress) == 128)
        #expect(progress.completedUnitCount == 768)
    }
}
