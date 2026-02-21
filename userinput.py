import pygame
import numpy as np
pygame.init()


# Main loop
def take_input():
    
    screen = pygame.display.set_mode((280, 280))
    clock = pygame.time.Clock()
    drawing = False
    teach=None
    
    while True:
        clock.tick(900)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                drawing = True
            elif event.type == pygame.MOUSEBUTTONUP:
                drawing = False
            elif event.type == pygame.KEYDOWN:
                # Get pixels
                small_surface = pygame.transform.smoothscale(screen, (28, 28))
                pixels = pygame.surfarray.array3d(small_surface)
                gray = (
                        0.299 * pixels[:, :, 0] +
                        0.587 * pixels[:, :, 1] +
                        0.114 * pixels[:, :, 2]
                        )
                gray= (gray/255).T
                x=gray.reshape(1,28,28)
                if event.key == pygame.K_c: screen.fill((0,0,0))
                if event.key == pygame.K_2:
                    teach=True
                    print (int(teach))
                    
                if event.key == pygame.K_s:
                    pygame.quit()
                    return x
                            
                    
        
        if drawing:
            pos = pygame.mouse.get_pos()
            pygame.draw.circle(screen, (255, 255, 255), pos, 10)
        
        pygame.display.update()
        