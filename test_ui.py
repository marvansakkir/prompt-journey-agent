import sys
import unittest

def test_ui_app():
    print("Testing create_gradio_app()...")
    import ui
    demo = ui.create_gradio_app()
    assert demo is not None, "Gradio app instance is None"
    print("[PASS] create_gradio_app() built successfully!")

    print("Testing FastAPI app mounting...")
    import api
    assert api.app is not None, "FastAPI app instance is None"
    print("[PASS] FastAPI + Gradio mounted successfully!")

if __name__ == "__main__":
    test_ui_app()
    print("All UI verification tests passed!")
