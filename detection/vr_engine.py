import cv2
import numpy as np

class VisualRhythmGenerator:
    def __init__(self, line_y, width):
        self.line_y = line_y
        self.width = width
        self.vr_map = []
        self._cached_array = None
        self._cache_dirty = True

    def update(self, frame):
        """Extracts the sampling line and adds it to the VR matrix."""
        # Ensure line_y is within frame bounds
        if self.line_y >= frame.shape[0]:
            return

        slice_row = frame[self.line_y, :, :]
        # Convert to grayscale for easier texture analysis later
        gray_slice = cv2.cvtColor(np.expand_dims(slice_row, axis=0), cv2.COLOR_BGR2GRAY)
        self.vr_map.append(gray_slice[0])
        self._cache_dirty = True

    def get_vr_image(self):
        """Returns the accumulated VR image with Time on the X-axis."""
        if not self.vr_map:
            return None
        
        if self._cache_dirty:
            # Transpose so columns are Time and rows are Space (Road Width)
            self._cached_array = np.array(self.vr_map).T
            self._cache_dirty = False
            
        return self._cached_array
