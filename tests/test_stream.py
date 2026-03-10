import unittest
import os
from dashboard.inference import video_stream

class TestVideoStream(unittest.TestCase):
    def test_generator_yields_frames(self):
        video_path = os.path.join(os.path.dirname(__file__), "..", "videos", "metro.mp4")
        model_path = os.path.join(os.path.dirname(__file__), "..", "yolov8l.pt")
        
        # fallback to smaller model if yolov8l is not present just for tests
        if not os.path.exists(model_path):
            model_path = os.path.join(os.path.dirname(__file__), "..", "yolov8n.pt")
            
        if not os.path.exists(video_path) or not os.path.exists(model_path):
            self.skipTest("Missing video or model file for integration test")
            
        # Get the generator
        gen = video_stream(video_path, model_path)
        
        frames_yielded = 0
        for i, output in enumerate(gen):
            self.assertIn("video_frame", output)
            self.assertIn("heatmap_frame", output)
            self.assertIn("fps", output)
            self.assertIn("people_count", output)
            self.assertIn("density", output)
            self.assertIn("zones", output)
            
            # verify dimensions due to resizing script
            self.assertEqual(output["video_frame"].shape[:2], (540, 960))
            self.assertEqual(output["heatmap_frame"].shape[:2], (540, 960))
            
            frames_yielded += 1
            if i >= 5: # Just test a few frames to verify generator logic works
                break
                
        self.assertGreater(frames_yielded, 0)

if __name__ == '__main__':
    unittest.main()
