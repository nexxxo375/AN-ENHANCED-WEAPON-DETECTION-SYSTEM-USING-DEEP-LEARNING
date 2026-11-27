"""Creates a small demonstration image dataset. Replace with real images for research."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import random

random.seed(42)
ROOT = Path(__file__).resolve().parent / "dataset" / "weapon_sample"
COLORS = [(18,30,46),(35,45,60),(72,68,65),(24,50,50)]

def noisy_background(size=96):
    im = Image.new("RGB", (size,size), random.choice(COLORS))
    d = ImageDraw.Draw(im)
    for _ in range(25):
        x,y=random.randrange(size),random.randrange(size)
        c=random.randrange(35,120)
        d.ellipse((x,y,x+random.randrange(2,10),y+random.randrange(2,10)),fill=(c,c,c))
    return im.filter(ImageFilter.GaussianBlur(.35))

def draw_sample(label, idx):
    im=noisy_background(); d=ImageDraw.Draw(im)
    angle=random.uniform(-25,25)
    layer=Image.new("RGBA",im.size,(0,0,0,0)); p=ImageDraw.Draw(layer)
    shade=random.choice([(10,10,12,255),(35,35,38,255),(65,55,45,255)])
    if label=="Pistol":
        p.rounded_rectangle((20,37,73,52),4,fill=shade); p.rectangle((56,49,69,75),fill=shade)
        p.rectangle((17,41,27,47),fill=shade); p.ellipse((43,49,57,63),outline=shade,width=4)
    elif label=="Knife":
        p.polygon([(14,47),(67,35),(78,47),(67,55)],fill=(175,180,185,255)); p.rectangle((67,39,85,54),fill=shade)
    else:
        # Benign everyday shapes: phone/book/cup-like objects.
        if idx%3==0: p.rounded_rectangle((30,20,65,78),6,fill=(30,90,145,255),outline=(180,210,230,255),width=2)
        elif idx%3==1: p.rectangle((22,28,74,68),fill=(120,55,45,255)); p.line((28,35,68,35),fill="white",width=2)
        else: p.ellipse((28,25,67,68),fill=(60,125,95,255)); p.arc((56,35,83,63),270,90,fill="white",width=4)
    layer=layer.rotate(angle,resample=Image.Resampling.BICUBIC)
    im=Image.alpha_composite(im.convert("RGBA"),layer).convert("RGB")
    return im

for label in ["Pistol","Knife","No_Weapon"]:
    folder=ROOT/label; folder.mkdir(parents=True,exist_ok=True)
    for i in range(180): draw_sample(label,i).save(folder/f"{label.lower()}_{i:03}.jpg",quality=90)
print(f"Created 540 demonstration images in {ROOT}")

