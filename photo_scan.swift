// Turns a folder of photos into a textured model with Apple's Object Capture. Run by photo_scan.py.
import Foundation
import AVFoundation
import ImageIO
import RealityKit
import UniformTypeIdentifiers

struct Problem: Error, CustomStringConvertible { let description: String }

func frames(of video: URL, into folder: URL, count: Int) async throws {
    let asset = AVURLAsset(url: video)
    let length = try await asset.load(.duration).seconds
    let reader = AVAssetImageGenerator(asset: asset)
    reader.appliesPreferredTrackTransform = true
    reader.requestedTimeToleranceBefore = .zero
    reader.requestedTimeToleranceAfter = CMTime(seconds: 0.1, preferredTimescale: 600)
    for k in 0..<count {
        let at = CMTime(seconds: length * (Double(k) + 0.5) / Double(count), preferredTimescale: 600)
        let image = try await reader.image(at: at).image
        let file = folder.appendingPathComponent(String(format: "frame_%04d.heic", k))
        guard let out = CGImageDestinationCreateWithURL(file as CFURL, UTType.heic.identifier as CFString, 1, nil) else {
            throw Problem(description: "cannot write \(file.path)")
        }
        CGImageDestinationAddImage(out, image, [kCGImageDestinationLossyCompressionQuality: 0.95] as CFDictionary)
        if !CGImageDestinationFinalize(out) { throw Problem(description: "cannot write \(file.path)") }
    }
}

// Where every photo was taken from and which way it looks, in the axes of the model.
@available(macOS 14.0, *)
func save(_ found: PhotogrammetrySession.Poses, beside out: URL) throws {
    var rows: [[String: Any]] = []
    for (id, pose) in found.posesBySample {
        let at = pose.translation, way = pose.rotation.act(SIMD3<Float>(0, 0, -1))
        rows.append(["file": found.urlsBySample[id]?.lastPathComponent ?? "\(id)",
                     "eye": [Double(at.x), Double(at.y), Double(at.z)], "toward": [Double(way.x), Double(way.y), Double(way.z)]])
    }
    try JSONSerialization.data(withJSONObject: rows).write(to: out.deletingPathExtension().appendingPathExtension("json"))
}

func scan(_ photos: URL, _ out: URL, _ detail: String, ordered: Bool, object: Bool) async throws {
    let details: [String: PhotogrammetrySession.Request.Detail] =
        ["preview": .preview, "reduced": .reduced, "medium": .medium, "full": .full, "raw": .raw]
    guard let level = details[detail] else { throw Problem(description: "unknown detail \(detail)") }
    var settings = PhotogrammetrySession.Configuration()
    settings.sampleOrdering = ordered ? .sequential : .unordered
    settings.isObjectMaskingEnabled = object
    let session = try PhotogrammetrySession(input: photos, configuration: settings)
    var wanted: [PhotogrammetrySession.Request] = [.modelFile(url: out, detail: level)]
    if #available(macOS 14.0, *) { wanted.append(.poses) }
    try session.process(requests: wanted)
    var last = -1
    for try await event in session.outputs {
        switch event {
        case .requestProgress(_, let share):
            let now = Int(share * 10)
            if now != last { last = now; print("PROGRESS \(now * 10)%") }
        case .requestError(let request, let error):
            if #available(macOS 14.0, *), case .poses = request { print("NOPOSES \(error)") } else { throw error }
        case .requestComplete(_, let result):
            if #available(macOS 14.0, *), case .poses(let found) = result {
                try save(found, beside: out)
            }
        case .invalidSample(let id, let reason): print("SKIPPED photo \(id): \(reason)")
        case .processingComplete: return
        case .processingCancelled: throw Problem(description: "the scan was cancelled")
        default: break
        }
    }
}

let words = CommandLine.arguments
setvbuf(stdout, nil, _IOLBF, 0)
do {
    if words.count == 2, words[1] == "check" {
        print(PhotogrammetrySession.isSupported ? "yes" : "no")
    } else if words.count == 5, words[1] == "frames" {
        try await frames(of: URL(fileURLWithPath: words[2]), into: URL(fileURLWithPath: words[3]), count: Int(words[4]) ?? 80)
    } else if words.count == 7, words[1] == "scan" {
        try await scan(URL(fileURLWithPath: words[2]), URL(fileURLWithPath: words[3]), words[4], ordered: words[5] == "ordered", object: words[6] == "object")
    } else {
        throw Problem(description: "wrong arguments")
    }
} catch {
    FileHandle.standardError.write("ERROR \(error)\n".data(using: .utf8)!)
    exit(1)
}
