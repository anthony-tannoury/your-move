import sys

import cv2


class CameraSelector:
    @staticmethod
    def list_cameras() -> dict[int, str]:
        if sys.platform == "darwin":
            from AVFoundation import AVCaptureDevice, AVMediaTypeMuxed, AVMediaTypeVideo
            devices = [*AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo),
                    *AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed)]
            devices.sort(key=lambda d: d.uniqueID())
            return {i: d.localizedName() for i, d in enumerate(devices)}

        found = {}
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found[i] = f"camera {i}"
            cap.release()
        return found

    @staticmethod
    def select_camera(index: int) -> str:
        cameras = CameraSelector.list_cameras()
        if index not in cameras:
            raise ValueError(f"Camera {index} not found.")
        return cameras[index]

    @staticmethod
    def choose_camera() -> tuple[int, str]:
        while True:
            cameras = CameraSelector.list_cameras()
            for i, name in cameras.items():
                print(f"{i}: {name}")
            choice = input("Camera number (ENTER to refresh): ").strip()
            if choice.isdigit():
                try:
                    return int(choice), cameras[int(choice)]
                except KeyError:
                    print(f"Camera {choice} not found.")
            print()
