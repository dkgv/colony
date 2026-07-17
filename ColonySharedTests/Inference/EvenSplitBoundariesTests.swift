import Foundation
import Testing
@testable import ColonyMac

struct EvenSplitBoundariesTests {

    // MARK: - Concrete split cases

    @Test func oneWorker_16layers_splitsAtHalf() {
        // 2 stages: coordinator [0..8), worker [8..16)
        #expect(evenSplitBoundaries(layerCount: 16, stages: 2) == [0, 8, 16])
    }

    @Test func twoWorkers_16layers_splitsInThirds() {
        // round(1*16/3)=5, round(2*16/3)=11
        // coordinator [0..5), worker-1 [5..11), worker-2 [11..16)
        #expect(evenSplitBoundaries(layerCount: 16, stages: 3) == [0, 5, 11, 16])
    }

    @Test func threeWorkers_16layers_splitsInQuarters() {
        // 4 stages, 16/4 = 4 exact
        #expect(evenSplitBoundaries(layerCount: 16, stages: 4) == [0, 4, 8, 12, 16])
    }

    @Test func oneWorker_15layers_roundsCorrectly() {
        // round(15/2) = round(7.5) = 8 (rounds up)
        #expect(evenSplitBoundaries(layerCount: 15, stages: 2) == [0, 8, 15])
    }

    @Test func twoWorkers_10layers() {
        // round(10/3)=3, round(20/3)=7
        #expect(evenSplitBoundaries(layerCount: 10, stages: 3) == [0, 3, 7, 10])
    }

    // MARK: - Structural invariants

    @Test func firstBoundaryIsAlwaysZero() {
        for stages in 1...6 {
            let b = evenSplitBoundaries(layerCount: 32, stages: stages)
            #expect(b.first == 0, "stages=\(stages)")
        }
    }

    @Test func lastBoundaryIsAlwaysLayerCount() {
        for L in [1, 8, 16, 32] {
            for stages in 1...4 {
                let b = evenSplitBoundaries(layerCount: L, stages: stages)
                #expect(b.last == L, "layerCount=\(L) stages=\(stages)")
            }
        }
    }

    @Test func countIsAlwaysStagesPlusOne() {
        for stages in 1...5 {
            let b = evenSplitBoundaries(layerCount: 16, stages: stages)
            #expect(b.count == stages + 1, "stages=\(stages)")
        }
    }

    @Test func boundariesAreMonotonicallyNonDecreasing() {
        for stages in 1...5 {
            let b = evenSplitBoundaries(layerCount: 16, stages: stages)
            for i in 0..<(b.count - 1) {
                #expect(b[i] <= b[i + 1], "stages=\(stages) i=\(i)")
            }
        }
    }

    // MARK: - Edge cases

    @Test func singleStageCoversAllLayers() {
        #expect(evenSplitBoundaries(layerCount: 16, stages: 1) == [0, 16])
    }

    @Test func singleLayerSingleStage() {
        #expect(evenSplitBoundaries(layerCount: 1, stages: 1) == [0, 1])
    }

    @Test func singleLayerTwoStages_coordinatorGetsIt() {
        // round(0.5) = 1; result is [0, 1, 1]: coordinator [0..1), worker [1..1) empty.
        // This is an edge case; the test pins the behavior so regressions are obvious.
        let b = evenSplitBoundaries(layerCount: 1, stages: 2)
        #expect(b == [0, 1, 1])
    }

    @Test func zeroLayersReturnsAllZeros() {
        let b = evenSplitBoundaries(layerCount: 0, stages: 2)
        #expect(b == [0, 0, 0])
    }
}
