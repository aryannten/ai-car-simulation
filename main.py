import pygame
import neat
import os
import pickle
import sys
from track import Track
from car import Car

pygame.init()
WIDTH, HEIGHT = 1200, 800
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("NEAT Self-Driving Car Simulation")
clock = pygame.time.Clock()
font = pygame.font.SysFont("Arial", 24)

# Global settings
GEN = 0
MAX_TIME_ALIVE = 1000 # Max frames a car can live without hitting a checkpoint
TRACK = Track(WIDTH, HEIGHT)  # Create track once at startup

def eval_genomes(genomes, config):
    global GEN
    GEN += 1
    
    nets = []
    cars = []
    ge = []
    
    track = TRACK
    
    for _, g in genomes:
        net = neat.nn.FeedForwardNetwork.create(g, config)
        nets.append(net)
        cars.append(Car(track))
        g.fitness = 0
        ge.append(g)
        
    run = True
    show_radars = False
    fast_forward = False
    frame_count = 0
    MAX_GEN_FRAMES = 1500  # Hard cap: generation ends after this many frames no matter what
    
    while run and len(cars) > 0 and frame_count < MAX_GEN_FRAMES:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    show_radars = not show_radars
                if event.key == pygame.K_f:
                    fast_forward = not fast_forward
                if event.key == pygame.K_ESCAPE:
                    run = False
                    
        frame_count += 1
        
        for i, car in enumerate(cars):
            if car.alive:
                output = nets[i].activate(car.get_data())
                # output[0]: steering, output[1]: throttle
                steering = output[0]
                throttle = output[1]
                car.update(steering, throttle)
                
                # Check for stagnation every 100 frames:
                # If angular progress hasn't increased enough, car is stuck/circling
                if car.time_alive % 100 == 0 and car.time_alive > 0:
                    if not hasattr(car, '_last_checked_progress'):
                        car._last_checked_progress = 0
                    current_progress = abs(getattr(car, 'angular_progress', 0))
                    if current_progress - car._last_checked_progress < 0.1:  # Less than ~6 degrees in 100 frames
                        car.alive = False
                    car._last_checked_progress = current_progress
                
                # Strict absolute time limit per car
                if car.time_alive > 1200:
                    car.alive = False
                    
                # Update genome fitness
                ge[i].fitness = car.distance_traveled * 0.1 + car.fitness
                
        # Remove dead cars
        cars_to_remove = []
        for i, car in enumerate(cars):
            if not car.alive:
                cars_to_remove.append(i)
                
        # Remove backwards to keep indices valid
        for i in reversed(cars_to_remove):
            cars.pop(i)
            nets.pop(i)
            ge.pop(i)
            
        if len(cars) == 0:
            break
            
        if not fast_forward:
            track.draw(screen)
            # track.draw_checkpoints(screen) # Uncomment for debugging
            
            for i, car in enumerate(cars):
                car.draw(screen)
                if show_radars and i == 0: # Only draw radar for the leading car to reduce visual noise
                    car.draw_radars(screen)
                    
            text_gen = font.render(f"Generation: {GEN}", True, (255, 255, 255))
            text_alive = font.render(f"Cars Alive: {len(cars)}", True, (255, 255, 255))
            screen.blit(text_gen, (10, 10))
            screen.blit(text_alive, (10, 40))
            
            pygame.display.flip()
            clock.tick(60)

def run_neat():
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, 'neat_config.txt')
    
    config = neat.config.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )
    
    p = neat.Population(config)
    
    # Add stdout reporter to show progress in the terminal
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    
    # Run for up to 10000 generations (will stop early if fitness_threshold is reached)
    best_genome = p.run(eval_genomes, 10000)
    
    # Save the best genome
    saves_dir = os.path.join(local_dir, 'saves')
    os.makedirs(saves_dir, exist_ok=True)
    with open(os.path.join(saves_dir, 'best_genome.pkl'), 'wb') as f:
        pickle.dump(best_genome, f)
        
    print("Saved best genome to saves/best_genome.pkl")

if __name__ == "__main__":
    run_neat()
