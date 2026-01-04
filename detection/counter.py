class LineCounter:
    def __init__(self, y_line=600, offset=25):
        self.y_line = y_line
        self.offset = offset 
        self.counted_ids = set()
        self.previous_y = {} # Tracks previous position to determine direction
        self.class_counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}

    def update(self, tracks, classes):
        """
        Logic for crossing a horizontal line in the lower foreground.
        """
        for tid, pos in tracks.items():
            x, y = pos
            
            if tid in self.previous_y:
                prev_y = self.previous_y[tid]
                
                # Logic: Vehicle crosses the line in either direction
                # From top to bottom (Oncoming) OR bottom to top (Receding)
                if (prev_y < self.y_line and y >= self.y_line) or \
                   (prev_y > self.y_line and y <= self.y_line):
                    
                    if tid not in self.counted_ids:
                        v_type = classes.get(tid, "car")
                        if v_type in self.class_counts:
                            self.class_counts[v_type] += 1
                        self.counted_ids.add(tid)
            
            self.previous_y[tid] = y
            
        return self.class_counts