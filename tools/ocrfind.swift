// ocrfind <image> <text>: the centre of the screenshot's text line that best matches <text>, in
// image pixels ("x y"), or nothing. Vision's on-device OCR, accurate mode (~80 ms for 1280x800).
import Vision
import Foundation
import ImageIO
let args = CommandLine.arguments
let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: args[1]) as CFURL, nil)!
let img = CGImageSourceCreateImageAtIndex(src, 0, nil)!
let want = args[2].lowercased().trimmingCharacters(in: .whitespaces)
let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.recognitionLanguages = ["en-US", "ru-RU"].filter { (try? req.supportedRecognitionLanguages().contains($0)) ?? false }
try VNImageRequestHandler(cgImage: img, options: [:]).perform([req])
var best: (score: Double, box: CGRect)? = nil
for o in req.results ?? [] {
  guard let c = o.topCandidates(1).first else { continue }
  let s = c.string.lowercased()
  var score = 0.0
  if s == want { score = 3 }
  else if let r = s.range(of: want) {
    // the words themselves, within a longer line: the box of just those characters
    score = 2
    if let b = try? c.boundingBox(for: r) { let bb = b.boundingBox; if best == nil || best!.score < score { best = (score, bb) }; continue }
  } else if want.contains(s) && s.count >= 3 { score = 1 }
  if score > 0 && (best == nil || best!.score < score) { best = (score, o.boundingBox) }
}
if let b = best?.box { print(Int(b.midX * Double(img.width)), Int((1 - b.midY) * Double(img.height))) }
