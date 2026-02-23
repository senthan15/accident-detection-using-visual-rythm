import math

class SpeedEstimator:
    def __init__(self, fps, pixel_to_meter=0.08):
        self.fps = fps
        self.ppm = pixel_to_meter  # Pixels to Meters scale
        self.history = {}  # Stores: {tid: (prev_x, prev_y)}

    def estimate(self, tid, x, y):
        """
        Calculates speed in km/h based on distance traveled between frames.
        """
        speed = 0
        if tid in self.history:
            prev_x, prev_y = self.history[tid]
            
            # Calculate Euclidean distance in pixels
            pixel_dist = math.sqrt((x - prev_x)**2 + (y - prev_y)**2)
            
            # Convert pixels to meters
            meters = pixel_dist * self.ppm
            
            # Speed = (Distance / Time) -> (meters * fps) * 3.6 for km/h
            speed = (meters * self.fps) * 3.6
            
        # Update history for the next frame
        self.history[tid] = (x, y)
        return speed