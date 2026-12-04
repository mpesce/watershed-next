// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "WatershedNextCore",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(name: "WatershedNextCore", targets: ["WatershedNextCore"]),
        .executable(name: "watershed-next-cli", targets: ["watershed-next-cli"]),
    ],
    targets: [
        // The Qwen4 Flash-MoE engine (C / Objective-C / Metal) behind a small C API.
        // Sources/CQwen4/Engine/ links to the engine headers in Engine/ at the repository root.
        .target(
            name: "CQwen4",
            exclude: ["Engine"],
            cSettings: [
                .define("ACCELERATE_NEW_LAPACK"),
                .unsafeFlags(["-fobjc-arc", "-Wno-unused-function"]),
            ],
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Foundation"),
                .linkedLibrary("z"),
            ]
        ),
        .target(
            name: "WatershedNextCore",
            dependencies: ["CQwen4"],
            resources: [
                // The Metal kernels, compiled at load time (MTLMathModeSafe, as the engine
                // was validated). A non-.metal extension so SwiftPM copies the source.
                .copy("Resources/qwen4_kernels.metalsrc")
            ]
        ),
        .executableTarget(
            name: "watershed-next-cli",
            dependencies: ["WatershedNextCore"]
        ),
        .testTarget(
            name: "WatershedNextCoreTests",
            dependencies: ["WatershedNextCore"]
        ),
    ]
)
