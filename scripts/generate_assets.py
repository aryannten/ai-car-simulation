import pygame
import os
import math

def create_car_asset(output_path):
    # Create a simple top-down car sprite (rect with a different colored front)
    width, height = 20, 40
    surface = pygame.Surface((width, height), pygame.SRCALPHA)
    
    # Body
    pygame.draw.rect(surface, (200, 50, 50), (0, 0, width, height), border_radius=4)
    # Windshield / Front indicator (to know which way is forward)
    pygame.draw.rect(surface, (100, 200, 255), (2, 8, width - 4, 8))
    # Roof
    pygame.draw.rect(surface, (150, 30, 30), (4, 16, width - 8, 12))
    
    # Save the surface as png
    pygame.image.save(surface, output_path)
    print(f"Saved car asset to {output_path}")

def create_track_asset(output_path):
    # Create a figure-8 track
    width, height = 1200, 800
    surface = pygame.Surface((width, height))
    # Background color (grass)
    surface.fill((34, 139, 34))
    
    # We will also create a border mask surface (track is transparent, grass is solid)
    mask_surface = pygame.Surface((width, height), pygame.SRCALPHA)
    mask_surface.fill((255, 255, 255, 255)) # Solid white for grass
    
    # Draw track (gray asphalt)
    track_color = (100, 100, 100)
    track_width = 100
    
    # Oval parameters
    margin = 150
    track_rect = pygame.Rect(margin, margin, width - 2 * margin, height - 2 * margin)
    
    # Draw thick lines for the track
    pygame.draw.rect(surface, track_color, track_rect, width=track_width, border_radius=200)
    
    # Draw transparent path on the mask
    pygame.draw.rect(mask_surface, (0, 0, 0, 0), track_rect, width=track_width, border_radius=200)
    
    # Add a start line
    start_line_color = (255, 255, 255)
    start_x = width // 2
    start_y = height - margin - track_width // 2
    
    for i in range(-track_width // 2, track_width // 2, 20):
        for j in range(0, 10, 5):
            # simple checkerboard
            color = (255, 255, 255) if (i//20 + j//5) % 2 == 0 else (0, 0, 0)
            pygame.draw.rect(surface, color, (start_x + j, start_y + i, 5, 20))

    pygame.image.save(surface, output_path)
    print(f"Saved track asset to {output_path}")
    
    border_path = output_path.replace(".png", "_border.png")
    pygame.image.save(mask_surface, border_path)
    print(f"Saved track border mask to {border_path}")


if __name__ == "__main__":
    pygame.init()
    
    assets_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'assets')
    os.makedirs(assets_dir, exist_ok=True)
    
    create_car_asset(os.path.join(assets_dir, 'car.png'))
    create_track_asset(os.path.join(assets_dir, 'track1.png'))
    
    pygame.quit()
