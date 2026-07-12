import pygame
import os

def process_car(src_path, dst_path):
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    # Load car and convert
    img = pygame.image.load(src_path).convert_alpha()
    
    # Make white background transparent
    # Pygame's set_colorkey makes a specific color transparent
    img.set_colorkey((255, 255, 255))
    
    # Scale down to reasonable car size (e.g., 30x60)
    # The image is probably a square. We will scale it and let the rect hold it.
    img = pygame.transform.scale(img, (40, 40)) 
    
    # Create a new surface to hold the clean image
    clean_car = pygame.Surface((40, 40), pygame.SRCALPHA)
    clean_car.blit(img, (0, 0))
    
    pygame.image.save(clean_car, dst_path)
    print(f"Processed car saved to {dst_path}")

def process_track(src_path, dst_track_path, dst_mask_path):
    pygame.init()
    # Load track and resize
    img = pygame.image.load(src_path).convert()
    img = pygame.transform.scale(img, (1200, 800))
    
    # Save the visual track
    pygame.image.save(img, dst_track_path)
    print(f"Processed track saved to {dst_track_path}")
    
    # Create a mask. We will assume the road is gray-ish and the grass is green-ish.
    # We will iterate through pixels. If the green channel is significantly higher than blue/red, it's grass.
    mask_surface = pygame.Surface((1200, 800), pygame.SRCALPHA)
    mask_surface.fill((0, 0, 0, 0)) # transparent by default (road)
    
    for x in range(1200):
        for y in range(800):
            r, g, b, a = img.get_at((x, y))
            # Simple heuristic for grass: green is dominant
            if g > r + 20 and g > b + 20:
                mask_surface.set_at((x, y), (255, 255, 255, 255)) # Solid white for border
                
    pygame.image.save(mask_surface, dst_mask_path)
    print(f"Processed track mask saved to {dst_mask_path}")

if __name__ == "__main__":
    car_src = r"C:\Users\Aryan\.gemini\antigravity-ide\brain\1fd526a9-05ae-4d5a-a508-280dc7896101\sleek_car_sprite_1782520241198.png"
    track_src = r"C:\Users\Aryan\.gemini\antigravity-ide\brain\1fd526a9-05ae-4d5a-a508-280dc7896101\track_map_1782520251726.png"
    
    assets_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'assets')
    os.makedirs(assets_dir, exist_ok=True)
    
    process_car(car_src, os.path.join(assets_dir, 'car.png'))
    process_track(track_src, os.path.join(assets_dir, 'track1.png'), os.path.join(assets_dir, 'track1_border.png'))
