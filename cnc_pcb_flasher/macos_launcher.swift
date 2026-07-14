import AppKit
import AVFoundation
import Foundation

func requestCameraAccess() -> Bool {
    switch AVCaptureDevice.authorizationStatus(for: .video) {
    case .authorized:
        return true
    case .denied, .restricted:
        return false
    case .notDetermined:
        let semaphore = DispatchSemaphore(value: 0)
        var granted = false
        AVCaptureDevice.requestAccess(for: .video) { result in
            granted = result
            semaphore.signal()
        }
        semaphore.wait()
        return granted
    @unknown default:
        return false
    }
}

let projectDirectory = "/Users/wenya/Applications/CNC Tools/cnc_pcb_flasher"
let python = projectDirectory + "/.venv/bin/python"
let script = projectDirectory + "/pcb_flasher.py"
let logPath = NSHomeDirectory() + "/Library/Logs/CNC PCB Flasher.log"

guard requestCameraAccess() else {
    let alert = NSAlert()
    alert.messageText = "Camera access is required"
    alert.informativeText = "Enable CNC PCB Flasher in System Settings → Privacy & Security → Camera, then reopen the app."
    alert.alertStyle = .critical
    alert.runModal()
    if let settings = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
        NSWorkspace.shared.open(settings)
    }
    exit(1)
}

FileManager.default.createFile(atPath: logPath, contents: nil)
let logHandle = FileHandle(forWritingAtPath: logPath)
logHandle?.seekToEndOfFile()

let process = Process()
process.executableURL = URL(fileURLWithPath: "/usr/bin/arch")
process.arguments = ["-arm64", python, script]
process.currentDirectoryURL = URL(fileURLWithPath: projectDirectory)
process.standardOutput = logHandle
process.standardError = logHandle

do {
    try process.run()
    process.waitUntilExit()
    logHandle?.closeFile()
    exit(process.terminationStatus)
} catch {
    let alert = NSAlert(error: error)
    alert.runModal()
    logHandle?.closeFile()
    exit(1)
}
