import pygame
import neat
import os
import pickle
import sys
from track import Track
from car import Car

def replay_genome():
    pygame.init()
    WIDTH, HEIGHT = 1200, 800
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("NEAT Replay")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 24)

    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, 'neat_config.txt')
    genome_path = os.path.join(local_dir, 'saves', 'best_genome.pkl')

    if not os.path.exists(genome_path):
        print(f"No saved genome found at {genome_path}")
        return

    # Load config and genome
    config = neat.config.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )
    
    with open(genome_path, 'rb') as f:
        genome = pickle.load(f)

    # Create network and car
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    track = Track(WIDTH, HEIGHT)
    car = Car(track)

    run = True
    show_radars = True

    while run:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    show_radars = not show_radars
                if event.key == pygame.K_ESCAPE:
                    run = False

        if car.alive:
            output = net.activate(car.get_data())
            steering = output[0]
            throttle = output[1]
            car.update(steering, throttle)

        track.draw(screen)
        car.draw(screen)
        
        if show_radars:
            car.draw_radars(screen)

        text_fitness = font.render(f"Fitness: {int(car.fitness + car.distance_traveled * 0.1)}", True, (255, 255, 255))
        screen.blit(text_fitness, (10, 10))

        if not car.alive:
            text_dead = font.render("CRASHED! Press ESC to quit.", True, (255, 0, 0))
            screen.blit(text_dead, (WIDTH//2 - 150, HEIGHT//2))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    replay_genome()
