"""Procedural PICO-8 scenery and shared pixel UI. No external assets."""
import random
import math
import pygame
from . import palette as p
from . import settings as cfg

class PixelFont:
    def __init__(self, size, bold=False):
        self.scale = max(2, round(size/9))
        self.font = pygame.font.SysFont('monospace', max(8, round(size/self.scale)), bold=bold)
    def render(self, text, antialias, color):
        s = self.font.render(str(text), False, color)
        return pygame.transform.scale(s, (max(1,s.get_width()*self.scale), max(1,s.get_height()*self.scale)))

def frame(s, rect, edge=p.LAVENDER, fill=p.BLACK, step=4):
    r=pygame.Rect(rect); x,y,w,h=r; k=step
    pts=[(x+k,y),(x+w-k,y),(x+w,y+k),(x+w,y+h-k),(x+w-k,y+h),(x+k,y+h),(x,y+h-k),(x,y+k)]
    pygame.draw.polygon(s,edge,pts)
    inner=r.inflate(-2*k,-2*k)
    if inner.width>0 and inner.height>0:
        pygame.draw.rect(s,fill,inner)
        pygame.draw.rect(s,fill,(x+k,y+k,w-2*k,h-2*k))

def scenery(menu=False):
    # 240 x 180, scaled 4x: same pixel grid as the original cat sprites.
    w,h=240,180; s=pygame.Surface((w,h)); s.fill(p.DARK_BLUE)
    rng=random.Random(801 if menu else 802)
    floor=150 if menu else cfg.FLOOR_Y//4
    def rect(c,x,y,w,h): pygame.draw.rect(s,c,(x,y,w,h))
    for _ in range(55):
        x=rng.randrange(w); y=rng.randrange(4,max(5,floor-15)); rect(p.LAVENDER if rng.random()<.75 else p.WHITE,x,y,1,1)
    pygame.draw.circle(s,p.YELLOW,(202,22),11); pygame.draw.circle(s,p.DARK_BLUE,(197,18),10)
    # Distant ruined skyline, dark silhouettes, open central play space.
    for x in range(-6,w,15):
        ht=rng.randrange(8,30); y=floor-ht
        rect(p.BLACK,x,y,13,ht)
        for j in (0,5,10): rect(p.BLACK,x+j,y-4,3,5)
        if ht>17: rect(p.DARK_BLUE,x+5,y+6,3,7)
    # Masonry confined to the sides. Smaller pillars in gameplay.
    for side in (0,1):
        width=27 if menu else 15
        for y in range(25,floor,7):
            x=0 if side==0 else w-width
            inset=rng.choice((0,0,1,3)); bx=x+(inset if side==0 else 0)
            rect(p.BLACK,bx,y,width-inset,7)
            rect(p.DARK_GRAY,bx+1,y+1,width-inset-2,5)
            rect(p.LAVENDER,bx+1,y+1,width-inset-3,1)
            if y%14==4: rect(p.BLACK,bx+width//2,y+2,1,4)
        # Broken arch segment, stepped outward from the column.
        for i in range(5):
            x=(width-5+i*5) if side==0 else (w-width-i*5-5)
            y=25+i*3
            if not menu and i>2: break
            rect(p.DARK_GRAY,x,y,9,6); rect(p.LAVENDER,x,y,8,1)
        bx=6 if side==0 else w-14
        rect(p.DARK_PURPLE,bx,45,8,23); rect(p.ORANGE,bx,45,8,1)
        pygame.draw.polygon(s,p.DARK_PURPLE,[(bx,68),(bx+4,73),(bx+7,68)])
        pygame.draw.lines(s,p.PEACH,True,[(bx+4,50),(bx+1,54),(bx+4,58),(bx+7,54)],1)
        for _ in range(11):
            x=(rng.randrange(width) if side==0 else w-1-rng.randrange(width)); y=rng.randrange(25,floor)
            rect(p.DARK_GREEN,x,y,2,3)
    rect(p.BLACK,0,floor,w,h-floor)
    for y in range(floor,h,7):
        x=-9 if (y-floor)//7%2 else 0
        while x<w:
            tw=rng.randrange(12,23); rect(p.DARK_GRAY,x+1,y+1,tw-2,5)
            if y==floor: rect(p.LAVENDER,x+1,y+1,tw-2,1)
            if rng.random()<.3: rect(p.BLACK,x+tw//2,y+3,3,1)
            if y==floor and rng.random()<.22: rect(p.DARK_GREEN,x+2,y,4,2)
            x+=tw
    if menu:
        pygame.draw.rect(s,p.LAVENDER,(2,2,w-4,h-4),1)
        for x in (3,w-9):
            for y in (3,h-9): pygame.draw.rect(s,p.LAVENDER,(x,y,6,6),1)
    return pygame.transform.scale(s,(cfg.WIDTH,cfg.HEIGHT))

def flames(s, menu, t):
    for x in ((cfg.WIDTH//5,4*cfg.WIDTH//5) if menu else (80,cfg.WIDTH-80)):
        y=(150*4 if menu else cfg.FLOOR_Y)-12
        pygame.draw.rect(s,p.DARK_GRAY,(x-12,y-44,24,44)); pygame.draw.rect(s,p.LAVENDER,(x-20,y-48,40,8))
        k=int(t*7)%3
        pts=[(x-12,y-52),(x-16,y-64),(x-8,y-76),(x-8,y-88-k*4),(x,y-80),(x+4,y-68),(x+12,y-76),(x+16,y-60),(x+8,y-52)]
        pygame.draw.polygon(s,p.BLUE,pts); pygame.draw.rect(s,p.WHITE,(x-4,y-64,8,12))
