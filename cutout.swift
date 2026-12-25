// Cuts the subject out of pictures with the Vision framework of macOS 14 and newer. Run by cutout.py; nothing leaves this Mac.
// cutout IN.png OUT.png [IN.png OUT.png ...]: writes a gray mask, and exits with 2 if a picture shows no subject.
import CoreImage
import Foundation
import Vision

let paths = Array(CommandLine.arguments.dropFirst())
guard #available(macOS 14.0, *) else {
    FileHandle.standardError.write("needs macOS 14\n".data(using: .utf8)!)
    exit(3)
}
let context = CIContext()
for k in stride(from: 0, to: paths.count - 1, by: 2) {
    let handler = VNImageRequestHandler(url: URL(fileURLWithPath: paths[k]))
    let request = VNGenerateForegroundInstanceMaskRequest()
    do {
        try handler.perform([request])
        guard let found = request.results?.first else { exit(2) }
        let mask = try found.generateScaledMaskForImage(forInstances: found.allInstances, from: handler)
        try context.writePNGRepresentation(of: CIImage(cvPixelBuffer: mask), to: URL(fileURLWithPath: paths[k + 1]),
                                           format: .L8, colorSpace: CGColorSpaceCreateDeviceGray())
    } catch {
        FileHandle.standardError.write("\(error)\n".data(using: .utf8)!)
        exit(1)
    }
}
