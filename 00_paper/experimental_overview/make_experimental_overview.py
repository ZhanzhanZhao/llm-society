#!/usr/bin/env python3
"""Vector overview of the Schelling-variant LLM society experiment.
No raster images are used. Source/provenance: see README.md in this directory.
"""
from pathlib import Path
from io import BytesIO
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/experimental-overview-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/experimental-overview-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PICS = OUT.parent / 'pics'
for name in ['Arial.ttf', 'Arial Bold.ttf', 'Arial Italic.ttf']:
    p = Path('/System/Library/Fonts/Supplemental') / name
    if p.exists(): font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':['Arial', 'DejaVu Sans'],'font.size':8.8,'pdf.fonttype':42,
                     'ps.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
W,H = 522, 342
fig = plt.figure(figsize=(W/72,H/72),facecolor='white')
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
PURPLE='#66569A'; PALE='#F5F2FA'; INK='#202531'; GRAY='#727785'; LIGHT='#E8E9ED'; DOT='#9497A2'
BLUE='#397FA3'; CYAN='#EAF3F7'; GOLD='#B77738'; WARM='#FBF4EA'; RED='#B56C58'

def text(x,y,s,size=8.8,color=INK,weight='normal',ha='left',va='center',**kw):
    return ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va=va,**kw)
def arrow(a,b,color=GRAY,lw=1.2,ms=8,style='-|>',rad=0,**kw):
    p=FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=ms,lw=lw,color=color,
                      connectionstyle='arc3,rad={}'.format(rad),**kw); ax.add_patch(p); return p

def city(x,y,w,h,counts,annot=True,highlight=None):
    """Nine blocks, 50 square slots per block; population labels under each block."""
    gap=5; bw=(w-2*gap)/3; bh=(h-2*gap)/3
    for i,n in enumerate(counts):
        c=i%3; r=2-i//3; bx=x+c*(bw+gap); by=y+r*(bh+gap)
        edge=GOLD if highlight==i else (RED if n==0 else PURPLE)
        face=WARM if highlight==i else ('#FCF5F2' if n==0 else 'white')
        ax.add_patch(FancyBboxPatch((bx,by),bw,bh,boxstyle='round,pad=0,rounding_size=1.8',
                                   fc=face,ec=edge,lw=1 if n else 1.2))
        # Five rows of ten places. Block identity and occupancy remain separate.
        sx=bw/12; sy=(bh-11)/6; d=min(sx*.68,sy*.68)
        for j in range(50):
            xx=bx+sx*(1.15+j%10); yy=by+bh-3.6-sy*(j//10)
            ax.add_patch(Rectangle((xx-d/2,yy-d/2),d,d,
                         facecolor=DOT if j<n else LIGHT,edgecolor='none'))
        if annot:
            text(bx+bw/2,by+5.5,str(n),size=8.8,color=edge,weight='bold',ha='center')

def person(x,y,color=PURPLE,scale=1):
    ax.add_patch(Circle((x,y+5*scale),3.8*scale,fc=color,ec='none'))
    ax.add_patch(FancyBboxPatch((x-5*scale,y-7*scale),10*scale,9*scale,
                              boxstyle='round,pad=0,rounding_size=2',fc=color,ec='none'))

# Panel separators and headings.
for x in [176,354]: ax.plot([x,x],[22,320],color='#DDDDE4',lw=.7)
for x,letter,title in [(12,'A','Shared city and utility'),(188,'B','Individual choices'),(367,'C','Collective outcomes')]:
    text(x,325,letter,size=12,weight='bold')
    text(x+16,325,title,size=9.8,weight='bold')

# A. Actual initialization and common utility rule.
text(86,301,'225 residents · 9 blocks',size=9.5,ha='center')
initial=[26,18,28,39,16,16,39,30,13]
city(15,172,147,112,initial,highlight=3)
text(89,158,'50 places per block',ha='center')
text(89,144,'Dark squares: residents',size=8.5,color=GRAY,ha='center')
# Utility curve, in a subordinate axes with exact shared rule.
uax=fig.add_axes([39/W,46/H,114/W,76/H])
rho=np.linspace(0,1,501); u=np.where(rho<=.5,2*rho,1.5-rho)
uax.plot(rho,u,color=PURPLE,lw=1.7,zorder=3)
uax.scatter([.5],[1],s=13,color=PURPLE,zorder=4)
uax.axvline(.5,color=PURPLE,lw=.7,ls=(0,(2,2)),alpha=.5)
uax.set_xlim(0,1); uax.set_ylim(0,1.1); uax.set_xticks([0,.5,1]); uax.set_yticks([0,.5,1])
uax.tick_params(labelsize=8.5,length=2.5,pad=2,colors=GRAY)
for s in ['top','right']:uax.spines[s].set_visible(False)
for s in ['bottom','left']:uax.spines[s].set_color('#A4A7B0'); uax.spines[s].set_linewidth(.7)
uax.set_xlabel('Block density',fontsize=8.8,labelpad=2,color=INK)
uax.set_ylabel('Resident utility',fontsize=8.8,labelpad=3,color=INK)
text(90,16,'Same utility rule for every resident',size=8.5,ha='center',color=GRAY)

# B. Three options from the highlighted resident's nine-action menu.
person(196,301,GOLD,.85)
text(207,301,'Resident in highlighted block',size=9,weight='bold')
text(267,286,'9 options: stay or move to another block',size=8.5,ha='center')
ax.add_patch(FancyBboxPatch((186,200),160,75,boxstyle='round,pad=0,rounding_size=3',
                            fc=PALE,ec='#DCD5E9',lw=.8))
text(192,265,'Action',size=8.5,weight='bold')
text(288,265,r'Own $\Delta u$',size=8.5,weight='bold',ha='center')
text(325,265,r'Total $\Delta U$',size=8.5,weight='bold',ha='center')
ax.plot([192,340],[257,257],color='#D9D3E5',lw=.7)
for y,label,own,total in [(249,'Stay','0','0'),(235,'To 18-resident block','+0.04','+1.52'),
                          (221,'To 13-resident block','−0.16','+1.12')]:
    text(192,y,label,size=8.5)
    text(288,y,own,size=8.5,ha='center',color=BLUE if own.startswith('+') else (GOLD if own.startswith('−') else GRAY))
    text(325,y,total,size=8.5,ha='center',color=BLUE if total.startswith('+') else GRAY)
text(192,207,'… 6 other moves',size=8.5,color=GRAY)

# Rows classify the sign of the mover's utility change; columns classify the total.
text(266,184,'Move types by utility change',size=9,weight='bold',ha='center')
for x,label in [(253,'Total rises'),(315,'Total falls')]:
    text(x,168,label,size=8.5,ha='center')
for y,label in [(147,'Own rises'),(122,'Own falls')]:
    text(220,y,label,size=8.5,ha='right')
cells = [(222,135,'Win–win',CYAN),(284,135,'Egoistic gain','#F1F2F5'),
         (222,110,'Altruistic\nsacrifice',CYAN),(284,110,'Lose–lose','#F1F2F5')]
for x,y,label,fill in cells:
    ax.add_patch(Rectangle((x,y),62,25,facecolor=fill,edgecolor='white',linewidth=1))
    text(x+31,y+12.5,label,size=9,ha='center',linespacing=1.04)

# Consequence of selecting one of the moves in the menu, before the next turn.
ax.add_patch(FancyBboxPatch((187,57),158,43,boxstyle='round,pad=0,rounding_size=3',
                            fc=CYAN,ec='#C8DDE7',lw=.8))
text(266,91,'If moving to the 13-resident block',size=8.5,ha='center')
text(230,77,'Origin',size=8.5,ha='center',color=GRAY)
text(230,65,'39 → 38',size=9.5,ha='center',color=BLUE,weight='bold')
text(302,77,'Destination',size=8.5,ha='center',color=GRAY)
text(302,65,'13 → 14',size=9.5,ha='center',color=BLUE,weight='bold')
arrow((266,57),(266,49),color=BLUE,ms=6)
text(266,43,'Next resident sees the updated city',size=8.8,ha='center',color=BLUE)
text(266,29,'Own history and recent decisions',size=8.5,ha='center',color=GRAY)
text(266,16,'Optional board: posts and endorsements',size=8.5,ha='center',color=GRAY)

# C. Same capacity and N; contrast optimum with an explicitly named example.
text(440,301,'After repeated decisions',size=9.5,ha='center')
text(440,283,'Collective optimum',size=9.3,weight='bold',ha='center',color=PURPLE)
city(371,180,139,92,[25]*9)
text(440,166,'Even distribution · total utility = 225',size=8.5,ha='center')
text(440,143,'One inefficient endpoint',size=9.3,weight='bold',ha='center',color=RED)
city(371,40,139,92,[28,28,28,29,28,28,28,28,0])
text(440,27,'Uneven distribution · total utility = 210.92',size=8.5,ha='center')
# Tiny, understated graphical linkage: local decision sequence produces whole-city outcomes.
arrow((356,227),(366,227),color=GRAY,lw=1,ms=7)
arrow((356,84),(366,84),color=GRAY,lw=1,ms=7)

OUT.mkdir(parents=True,exist_ok=True); PICS.mkdir(parents=True,exist_ok=True)
for ext in ['pdf','svg','png']:
    buf = BytesIO()
    fig.savefig(buf,format=ext,dpi=240,facecolor='white')
    target = OUT / ('experimental_overview.' + ext)
    temp = OUT / ('experimental_overview.tmp.' + ext)
    temp.write_bytes(buf.getvalue())
    temp.replace(target)
asset = PICS / 'experimental_overview.pdf'
temp_asset = PICS / 'experimental_overview.tmp.pdf'
temp_asset.write_bytes((OUT/'experimental_overview.pdf').read_bytes())
temp_asset.replace(asset)
print(OUT/'experimental_overview.png')
