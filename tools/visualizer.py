import tkinter as tk
import math
import time
import threading

# Color palette corresponding to agent state
STATE_COLORS = {
    "idle": "#6C5CE7",       # Siri Purple
    "listening": "#00CEC9",  # Bixby Cyan
    "thinking": "#FDCB6E",   # Siri Yellow
    "speaking": "#E84393"    # Siri Pink
}


class VisualizerState:
    def __init__(self):
        self.state = "idle"  # idle, listening, thinking, speaking
        self.last_update = time.time()
        self.lock = threading.Lock()
        
    def set_state(self, new_state):
        with self.lock:
            self.state = new_state
            self.last_update = time.time()
            
    def get_state(self):
        with self.lock:
            return self.state


# Global thread-safe state holder
vis_state = VisualizerState()


class SiriOrbApp(tk.Tk):
    def __init__(self):
        super().__init__()
        
        # Borderless window
        self.overrideredirect(True)
        # Always on top
        self.attributes("-topmost", True)
        
        # Make black canvas background transparent (Windows only trick)
        self.config(bg="black")
        self.attributes("-transparentcolor", "black")
        
        # Window size & placement
        self.width = 130
        self.height = 130
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        
        # Place in bottom-right corner with offsets
        self.x = screen_w - self.width - 40
        self.y = screen_h - self.height - 80
        self.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")
        
        # Setup Canvas
        self.canvas = tk.Canvas(self, width=self.width, height=self.height, bg="black", highlightthickness=0)
        self.canvas.pack()
        
        # Enable mouse dragging/repositioning
        self.canvas.bind("<Button-1>", self.start_drag)
        self.canvas.bind("<B1-Motion>", self.drag)
        
        self.animation_step = 0
        self._closing = False
        self._anim_after_id = None
        self.protocol("WM_DELETE_WINDOW", self.safe_close)
        self.animate()

    def safe_close(self):
        """Cancel scheduled Tkinter after() callbacks cleanly before destroying the window."""
        if self._closing:
            return
        self._closing = True
        if self._anim_after_id is not None:
            try:
                self.after_cancel(self._anim_after_id)
            except Exception:
                pass
            self._anim_after_id = None
        try:
            self.quit()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass
        
    def start_drag(self, event):
        self._drag_x = event.x
        self._drag_y = event.y
        
    def drag(self, event):
        deltax = event.x - self._drag_x
        deltay = event.y - self._drag_y
        x = self.winfo_x() + deltax
        y = self.winfo_y() + deltay
        self.geometry(f"+{x}+{y}")
        
    def animate(self):
        if self._closing:
            return
        try:
            if not self.winfo_exists():
                return
        except Exception:
            return
        self.canvas.delete("all")
        
        # Retrieve current dynamic state
        state = vis_state.get_state()
        color = STATE_COLORS.get(state, "#6C5CE7")
        
        center_x = self.width / 2
        center_y = self.height / 2
        
        self.animation_step += 1
        t = self.animation_step * 0.1
        
        if state == "idle":
            # Gentle, slow pulsing orb
            pulse = math.sin(t) * 4
            r = 30 + pulse
            self._draw_glowing_circle(center_x, center_y, r, color)
            
        elif state == "listening":
            # Active rapidly shimmer-pulsing orb
            pulse = math.sin(t * 2.5) * 8
            r = 36 + pulse
            self._draw_glowing_circle(center_x, center_y, r, color)
            self._draw_glowing_circle(center_x, center_y, r - 5, "#FFFFFF", alpha_width=1.5)
            
        elif state == "thinking":
            # Nested spinning loading lines
            for i in range(3):
                offset_r = (i * 8) + (math.sin(t + i) * 3) + 16
                self.canvas.create_oval(
                    center_x - offset_r, center_y - offset_r,
                    center_x + offset_r, center_y + offset_r,
                    outline=color, width=2
                )
            self._draw_glowing_circle(center_x, center_y, 16, color)
            
        elif state == "speaking":
            # Deep, vocal waveform pulse expansions
            pulse = math.sin(t * 3.5) * 12
            r = 40 + pulse
            self._draw_glowing_circle(center_x, center_y, r, color)
            self._draw_glowing_circle(center_x, center_y, r - 6, "#FFFFFF", alpha_width=2)
            
        if not self._closing:
            self._anim_after_id = self.after(30, self.animate)
        
    def _draw_glowing_circle(self, cx, cy, r, hex_color, alpha_width=2.5):
        # Multi-layer glow effect
        for offset in range(4, 0, -1):
            width = offset * alpha_width
            self.canvas.create_oval(
                cx - r - offset, cy - r - offset,
                cx + r + offset, cy + r + offset,
                outline=hex_color, width=width
            )
        # Core solid orb
        self.canvas.create_oval(
            cx - r, cy - r, cx + r, cy + r,
            fill=hex_color, outline=""
        )


def start_visualizer_window():
    """Initializes and runs the Tkinter assistant visualizer loop (blocking), exiting cleanly on Ctrl+C."""
    app = SiriOrbApp()
    poll_id = [None]

    def _poll_interrupt():
        if app._closing:
            return
        try:
            if app.winfo_exists():
                poll_id[0] = app.after(200, _poll_interrupt)
        except Exception:
            pass

    poll_id[0] = app.after(200, _poll_interrupt)
    try:
        app.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        if poll_id[0] is not None:
            try:
                app.after_cancel(poll_id[0])
            except Exception:
                pass
            poll_id[0] = None
        app.safe_close()
        print("\n[Visualizer] Voice session closed.")
