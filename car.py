import pygame
import math
import os

class Car:
    def __init__(self, track):
        self.track = track
        assets_dir = os.path.join(os.path.dirname(__file__), 'assets')
        self.original_image = pygame.image.load(os.path.join(assets_dir, 'car.png')).convert_alpha()
        # Most top-down car assets point UP, but our physics assume 0 degrees is RIGHT.
        # We rotate the base image by -90 degrees so it visually matches the physics engine.
        self.original_image = pygame.transform.rotate(self.original_image, -90)
        self.image = self.original_image
        self.rect = self.image.get_rect()
        
        self.x = track.start_x
        self.y = track.start_y
        self.angle = track.start_angle
        self.speed = 0
        
        self.alive = True
        self.radars = [] # List of (x, y, dist) for the hit points
        self.sensor_angles = [-90, -45, 0, 45, 90]
        
        # Fitness tracking
        self.distance_traveled = 0
        self.current_checkpoint_idx = 0
        self.fitness = 0
        self.time_alive = 0
        
        # Position the rect at the start before first sensor update
        self.rect.center = (int(self.x), int(self.y))
        
        # Initialize sensors for the first frame
        self.update_radars()
        
    def update(self, steering, throttle):
        if not self.alive:
            return
            
        self.time_alive += 1
        
        # throttle is expected to be between -1 and 1
        # steering is expected to be between -1 and 1
        acceleration = throttle * 0.5
        self.speed += acceleration
        self.speed = max(0, min(self.speed, 15)) # limit speed between 0 and 15
        
        if self.speed > 0:
            turn_speed = steering * 0.2 * (self.speed / 15.0) # turn radius depends on speed
            self.angle += turn_speed
            
        # Update position
        dx = math.cos(self.angle) * self.speed
        dy = math.sin(self.angle) * self.speed
        self.x += dx
        self.y -= dy # Pygame y goes down, but math sin goes up, so subtract
        
        self.distance_traveled += self.speed
        
        self.rect.center = (int(self.x), int(self.y))
        
        # Rotate image for rendering
        self.image = pygame.transform.rotate(self.original_image, math.degrees(self.angle))
        self.rect = self.image.get_rect(center=self.rect.center)
        
        self.check_collision()
        self.update_radars()
        self.update_checkpoints()
        
    def check_collision(self):
        # Create mask for the car
        car_mask = pygame.mask.from_surface(self.image)
        # Offset for the overlap check
        offset = (self.rect.left, self.rect.top)
        
        if self.track.mask.overlap(car_mask, offset):
            self.alive = False

    def update_radars(self):
        self.radars.clear()
        max_dist = 200
        
        for deg in self.sensor_angles:
            angle = self.angle - math.radians(deg)
            x = int(self.rect.centerx)
            y = int(self.rect.centery)
            
            dist = 0
            while dist < max_dist:
                x = int(self.rect.centerx + math.cos(angle) * dist)
                y = int(self.rect.centery - math.sin(angle) * dist)
                
                if x < 0 or x >= self.track.width or y < 0 or y >= self.track.height:
                    break
                    
                # Check if this pixel is in the track mask (solid grass = border)
                if self.track.mask.get_at((x, y)):
                    break
                    
                dist += 5 # Step size
                
            self.radars.append((x, y, dist))
            
    def update_checkpoints(self):
        # We replace the rigid checkpoint system with an angular progress system.
        # This works for any closed loop track around the center.
        cx = self.track.width // 2
        cy = self.track.height // 2
        
        # Calculate current angle from center of track
        current_angle = math.atan2(self.y - cy, self.x - cx)
        
        if not hasattr(self, 'prev_track_angle'):
            self.prev_track_angle = current_angle
            self.angular_progress = 0
            
        # Calculate angle difference
        delta = current_angle - self.prev_track_angle
        
        # Normalize delta to -pi to pi
        while delta > math.pi: delta -= 2 * math.pi
        while delta < -math.pi: delta += 2 * math.pi
        
        # Add to total progress (assuming counter-clockwise is positive)
        # We take the absolute value so it can learn to drive either way, 
        # or we can just add it and it will learn to maximize it in one direction.
        # Let's take absolute for flexibility, but wait, doing donuts shouldn't be rewarded.
        # Actually, donuts don't change the angle from the center much.
        self.angular_progress += delta
        self.prev_track_angle = current_angle
        
        # Fitness is strongly based on how many radians it sweeps around the track
        self.fitness = abs(self.angular_progress) * 1000
            
    def get_data(self):
        # Return normalized distances for neural net
        max_dist = 200
        return [r[2] / max_dist for r in self.radars]
        
    def draw(self, screen):
        screen.blit(self.image, self.rect.topleft)
        
    def draw_radars(self, screen):
        for r in self.radars:
            pygame.draw.line(screen, (0, 255, 0), self.rect.center, (r[0], r[1]), 1)
            pygame.draw.circle(screen, (0, 255, 0), (r[0], r[1]), 3)
