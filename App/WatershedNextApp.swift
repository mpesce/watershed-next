import SwiftUI

@main
struct WatershedNextApp: App {
    @State private var model = AppModel()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environment(model)
                .task { model.start() }
        }
        .onChange(of: scenePhase) { _, phase in
            // Stop GPU work as soon as we stop being the active app: iOS kills
            // GPU command buffers submitted from the background.
            model.setForeground(phase == .active)
        }
    }
}
