import pygame
import os
import math


class Track:
    def __init__(self, screen_width, screen_height):
        self.width = screen_width
        self.height = screen_height

        assets_dir = os.path.join(os.path.dirname(__file__), 'assets')

        # Load and scale the visual map
        raw_image = pygame.image.load(os.path.join(assets_dir, 'track1.png')).convert()
        self.image = pygame.transform.smoothscale(raw_image, (screen_width, screen_height))

        # Load the pre-made border mask image
        # In track1_border.png: white = road, black = wall/grass
        raw_border = pygame.image.load(os.path.join(assets_dir, 'track1_border.png')).convert()
        border_scaled = pygame.transform.smoothscale(raw_border, (screen_width, screen_height))

        # Build collision mask from the border image
        # We need a mask where set bits = wall (non-road)
        # border image: black (0,0,0) = wall, white (255,255,255) = road
        # After smoothscale, anti-aliasing creates gray pixels — threshold them
        import numpy as np
        import pygame.surfarray as surfarray

        border_pixels = surfarray.pixels3d(border_scaled)
        brightness = np.max(border_pixels, axis=2)
        is_wall = brightness > 128  # Bright (white) pixels = wall/grass, dark (black) = road
        del border_pixels

        # Build a surface for the mask
        border_surface = pygame.Surface((screen_width, screen_height), pygame.SRCALPHA)
        border_alpha = surfarray.pixels_alpha(border_surface)
        border_alpha[is_wall] = 255  # Opaque where wall
        del border_alpha

        self.mask = pygame.mask.from_surface(border_surface)

        # Find start position
        self._find_start_position()

        print(f"Track loaded: start at ({self.start_x}, {self.start_y}), angle={math.degrees(self.start_angle):.1f}°")

    def _find_start_position(self):
        """Find the start/finish line and place the car there."""
        import numpy as np
        import pygame.surfarray as surfarray
        pixels = surfarray.pixels3d(self.image)

        # The start/finish line has a black-and-white checkered pattern on the road.
        # Look in the bottom third of the image for very dark pixels that are on the road.
        # The checkered flag squares are nearly black — darker than the gray road.
        bottom_third_start = self.height * 2 // 3
        bottom = pixels[:, bottom_third_start:, :]

        # Find very dark pixels (the black squares of the checkered flag)
        is_very_dark = np.max(bottom, axis=2) < 30

        dark_coords = np.where(is_very_dark)
        del pixels

        if len(dark_coords[0]) > 0:
            # surfarray is (W, H) — coords[0] = x, coords[1] = y (offset)
            start_x = int(dark_coords[0].mean())
            start_y_raw = int(dark_coords[1].mean()) + bottom_third_start

            # The checkered flag sits on the road surface. Find the vertical
            # extent of the road at this x and center the car in it.
            road_top = start_y_raw
            road_bot = start_y_raw
            for y in range(start_y_raw, -1, -1):
                if self.mask.get_at((start_x, y)):
                    road_top = y + 1
                    break
            for y in range(start_y_raw, self.height):
                if self.mask.get_at((start_x, y)):
                    road_bot = y - 1
                    break

            self.start_x = start_x
            self.start_y = (road_top + road_bot) // 2
        else:
            # Fallback: center bottom of the road
            self.start_x = self.width // 2
            self.start_y = self.height - 100
            for y in range(self.height * 3 // 4, self.height - 10):
                if not self.mask.get_at((self.width // 2, y)):
                    self.start_y = y
                    break

        # Verify start position is on road, if not nudge it
        if self.mask.get_at((self.start_x, self.start_y)):
            print(f"WARNING: Start position ({self.start_x}, {self.start_y}) is on a wall! Searching for road...")
            for radius in range(1, 50):
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        nx, ny = self.start_x + dx, self.start_y + dy
                        if 0 <= nx < self.width and 0 <= ny < self.height:
                            if not self.mask.get_at((nx, ny)):
                                self.start_x = nx
                                self.start_y = ny
                                print(f"  Found road at ({nx}, {ny})")
                                self.start_angle = 0
                                self.checkpoints = self._generate_checkpoints()
                                return

        # At the bottom of the track, the road runs horizontally.
        # Determine which direction has more open road (left vs right)
        # to set the start angle correctly.
        road_left = 0
        road_right = 0
        for dist in range(1, 200):
            lx = self.start_x - dist
            rx = self.start_x + dist
            if lx >= 0 and not self.mask.get_at((lx, self.start_y)):
                road_left += 1
            if rx < self.width and not self.mask.get_at((rx, self.start_y)):
                road_right += 1

        if road_right >= road_left:
            self.start_angle = 0  # Facing right (clockwise track)
        else:
            self.start_angle = math.pi  # Facing left

        self.checkpoints = self._generate_checkpoints()

    def _generate_checkpoints(self):
        """Generate checkpoints around an elliptical track."""
        checkpoints = []
        num_points = 36
        cx = self.width // 2
        cy = self.height // 2

        radius_x = self.width * 0.35
        radius_y = self.height * 0.35

        for i in range(num_points):
            angle = (i / num_points) * 2 * math.pi - math.pi / 2
            x = cx + radius_x * math.cos(angle)
            y = cy + radius_y * math.sin(angle)
            checkpoints.append((int(x), int(y)))

        return checkpoints

    def draw(self, screen):
        screen.blit(self.image, (0, 0))

    def draw_checkpoints(self, screen):
        for i, cp in enumerate(self.checkpoints):
            pygame.draw.circle(screen, (255, 255, 0), cp, 5)
            nxt = self.checkpoints[(i + 1) % len(self.checkpoints)]
            pygame.draw.line(screen, (255, 255, 0), cp, nxt, 1)
