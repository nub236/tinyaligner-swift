// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "TinyAligner",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "TinyAligner", targets: ["TinyAligner"]),
        .executable(name: "ta-check", targets: ["ta-check"]),
    ],
    targets: [
        .target(
            name: "TinyAligner",
            resources: [
                .copy("Resources/TinyAligner.mlpackage"),
                .copy("Resources/lexicon_en.json"),
                .copy("Resources/g2p_weights.bin"),
            ]
        ),
        .executableTarget(name: "ta-check", dependencies: ["TinyAligner"]),
    ]
)
