#pragma once

#include <string_view>

namespace cpgeo::detail
{
    inline constexpr std::string_view surface_viewer = R"CPGEO(<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CPGEO · 曲面查看器</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#182e38;font:15px/1.5 system-ui,sans-serif}
main{max-width:1600px;margin:auto;padding:clamp(12px,3vw,42px)}header,.toolbar,.views,.panel header,footer{display:flex;align-items:center;gap:12px}
header,.panel header{justify-content:space-between}h1,h2,p{margin:0}h1{font-size:clamp(22px,3vw,32px)}h2{font-size:18px}
.toolbar{flex-wrap:wrap;margin:14px 0;color:#475d68}.toolbar span{margin-right:auto}
button,input,select{font:inherit;padding:4px 8px;border:1px solid #b6c7cc;border-radius:4px;background:white;color:inherit}input{width:8em}
.touch-help{display:none}@media(any-pointer:coarse){.touch-help{display:inline}}@media(pointer:coarse){.mouse-help{display:none}}
.views{align-items:stretch}.panel{flex:1;min-width:0;border:1px solid #b8c9ce;border-radius:8px;overflow:hidden;background:white}
.panel header{padding:10px 14px;min-height:51px;border-bottom:1px solid #d8e2e5}
canvas{display:block;width:100%;height:clamp(280px,53vh,680px);touch-action:none;cursor:grab}canvas:active{cursor:grabbing}
footer{align-items:baseline;flex-wrap:wrap;margin-top:14px;padding:12px 15px;background:white;border-left:4px solid #cc3446}
output{font-variant-numeric:tabular-nums;overflow-wrap:anywhere}#summary{color:#50656d}
@media(max-width:720px){.views{flex-direction:column}.panel{width:100%}canvas{height:32vh;min-height:200px}}
</style></head><body><main>
<header><h1>曲面查看器</h1><span id="summary"></span></header>
<div class="toolbar"><span class="mouse-help">点击选点 · 左键旋转 · 中键平移 · 右键或滚轮缩放 · Ctrl + 左键滚转</span>
<span class="touch-help">轻点选点 · 单指拖动旋转 · 双指捏合缩放、同向拖动平移</span>
<label>控制点编号 <input id="index" type="number" min="0" step="1" placeholder="从 0 开始"></label><button id="reset">重置视角</button></div>
<div class="views"><section class="panel"><header><h2>单位球</h2><span>参考节点</span></header>
<canvas id="sphere" aria-label="参考球三角网格"></canvas></section>
<section class="panel"><header><h2>物理曲面</h2><select id="mode" aria-label="物理曲面显示方式">
<option value="controls">控制网格</option><option value="mapped">映射曲面（节点采样）</option></select></header>
<canvas id="physical" aria-label="物理曲面三角网格"></canvas></section></div>
<footer aria-live="polite"><strong id="selection">请选择控制点</strong><output id="coords"></output></footer></main>
<script id="geometry" type="application/json">%GEOMETRY%</script>
<script>
'use strict';
const model = JSON.parse(document.querySelector('#geometry').textContent);
const indexInput = document.querySelector('#index'), mode = document.querySelector('#mode');
indexInput.max = model.controls.length - 1;
document.querySelector('#summary').textContent = model.controls.length.toLocaleString() + ' 个控制点 · ' + model.faces.length.toLocaleString() + ' 个三角面';
let selected = -1;
function selectPoint(index) {
    selected = Number.isInteger(index) && index >= 0 && index < model.controls.length ? index : -1;
    indexInput.value = selected < 0 ? '' : selected;
    document.querySelector('#selection').textContent = selected < 0 ? '请选择控制点' : '控制点 #' + selected;
    const format = point => '(' + point.map(v => Number(v.toPrecision(9))).join(', ') + ')';
    document.querySelector('#coords').textContent = selected < 0 ? '' :
        '单位球 ' + format(model.reference[selected]) + '　 控制点 ' + format(model.controls[selected]) + '　 映射位置 ' + format(model.mapped[selected]);
    for (const view of views) view.highlight();
}

)CPGEO"
R"CPGEO(// Orthographic projection and a per-pixel depth buffer keep selection on the visible surface.
class MeshView {
    constructor(canvas, points, sphere) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d',{willReadFrequently:true});
        this.sphere = sphere;
        this.setPoints(points);
        new ResizeObserver(() => this.schedule()).observe(canvas);
        const pointers = new Map();
        let pinch;
        const fingerPair = () => {
            const [a,b] = pointers.values();
            return {x:(a.x+b.x)/2, y:(a.y+b.y)/2, distance:Math.hypot(a.x-b.x,a.y-b.y)};
        };
        const beginPinch = () => {
            this.motion = null;
            pinch = {...fingerPair(), zoom:this.zoom, center:this.centerOffset()};
        };
        canvas.onpointerdown = event => {
            const touch = event.pointerType === 'touch';
            if (event.button > 2 || (pointers.size && !(touch && pointers.values().next().value.touch))) return;
            this.motion = null;
            event.preventDefault();
            canvas.setPointerCapture(event.pointerId);
            let action = 'rotate';
            if (!touch) {
                if (event.button === 1) action = 'pan';
                else if (event.button === 2 || (event.shiftKey && event.ctrlKey)) action = 'dolly';
                else if (event.shiftKey) action = 'pan';
                else if (event.ctrlKey) action = 'spin';
            }
            pointers.set(event.pointerId,{action, touch, canPick:action === 'rotate', x:event.clientX, y:event.clientY,
                startX:event.clientX, startY:event.clientY, moved:false});
            if (pointers.size > 1) {
                for (const pointer of pointers.values()) pointer.canPick = false;
                if (pointers.size === 2) beginPinch();
            }
        };
        canvas.oncontextmenu = event => event.preventDefault();
        canvas.onpointermove = event => {
            const drag = pointers.get(event.pointerId);
            if (!drag) return;
            const x = event.clientX, y = event.clientY;
            const oldX = drag.moved ? drag.x : drag.startX, oldY = drag.moved ? drag.y : drag.startY;
            drag.x = x; drag.y = y;
            const w = canvas.clientWidth, h = canvas.clientHeight;
            if (pointers.size === 2) {
                const pair = fingerPair();
                if (pinch.distance < 8) {
                    beginPinch();
                    return;
                }
                // Pinching changes magnification. Only midpoint travel translates the model.
                this.motion = {zoom:this.clampZoom(pinch.zoom*pair.distance/pinch.distance),
                    x:pinch.center.x+pair.x-pinch.x, y:pinch.center.y+pair.y-pinch.y,
                    time:this.motion?.time ?? performance.now()};
                this.schedule();
                return;
            }
            if (pointers.size !== 1 || (!drag.moved && Math.hypot(x-drag.startX,y-drag.startY) < 4)) return;
            this.motion = null;
            drag.moved = true;
            const dx = x-oldX, dy = y-oldY;
            switch (drag.action) {
            case 'rotate': {
                // VTK TrackballCamera: azimuth about ViewUp, then elevation about camera right.
                const sweep = 200 * Math.PI / 180;
                this.rotateAxes('back','right',-sweep*dx/w);
                this.rotateAxes('back','up',sweep*dy/h);
                break;
            }
            case 'pan':
                this.pan(dx,dy,this.focus);
                break;
            case 'dolly':
                this.dolly(-20*dy/h);
                break;
            case 'spin': {
                const box = canvas.getBoundingClientRect();
                const cx = box.left+w/2, cy = box.top+h/2;
                const angle = Math.atan2(cy-y,x-cx) - Math.atan2(cy-oldY,oldX-cx);
                this.rotateAxes('up','right',angle);
                break;
            }
            }
            this.schedule();
        };
        const endPointer = event => {
            const drag = pointers.get(event.pointerId);
            if (!drag) return;
            pointers.delete(event.pointerId);
            if (event.type === 'pointerup' && drag.canPick && !drag.moved)
                this.pick(event.offsetX,event.offsetY);
            if (event.type !== 'pointerup') this.motion = null;
            if (pointers.size === 2) beginPinch();
            else if (pointers.size === 1) {
                // Resume one-finger rotation from its current contact, ignoring lift-off jitter.
                const remaining = pointers.values().next().value;
                remaining.startX=remaining.x; remaining.startY=remaining.y; remaining.moved=false;
            }
        };
        canvas.onpointerup = canvas.onpointercancel = canvas.onlostpointercapture = endPointer;
        canvas.onwheel = event => {
            event.preventDefault();
            this.motion = null;
            const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
            this.dolly(-2*Math.max(-1,Math.min(1,event.deltaY*unit/100)));
            this.schedule();
        };
    }
    rotateAxes(first,second,angle) {
        const a=this[first], b=this[second], c=Math.cos(angle), s=Math.sin(angle);
        this[first]=a.map((v,i) => c*v+s*b[i]);
        this[second]=b.map((v,i) => c*v-s*a[i]);
    }
    clampZoom(zoom) {
        return Math.min(80,Math.max(.25,zoom));
    }
    pan(dx,dy,focus) {
        const scale = this.scale();
        this.focus = focus.map((value,i) => value + (dy*this.up[i]-dx*this.right[i])/scale);
    }
    dolly(exponent) {
        this.zoom=this.clampZoom(this.zoom * 1.1**exponent);
    }
    scale() {
        return .45*Math.min(this.canvas.clientWidth,this.canvas.clientHeight)*this.zoom;
    }
    centerOffset() {
        const scale=this.scale();
        const along=axis => this.focus[0]*axis[0]+this.focus[1]*axis[1]+this.focus[2]*axis[2];
        return {x:-scale*along(this.right), y:scale*along(this.up)};
    }
    advancePinch(now) {
        const target=this.motion, center=this.centerOffset();
        const dx=target.x-center.x, dy=target.y-center.y, logRatio=Math.log(target.zoom/this.zoom);
        // Smooth in screen pixels and log scale. Stop once the residual is below a tenth of a pixel.
        const done=Math.max(Math.hypot(dx,dy),Math.abs(Math.expm1(logRatio))*this.scale())<.1;
        const blend=done ? 1 : -Math.expm1(-Math.max(1,now-target.time)/32);
        this.zoom*=Math.exp(blend*logRatio);
        const scaled=this.centerOffset();
        this.pan(center.x-scaled.x+blend*dx,center.y-scaled.y+blend*dy,this.focus);
        target.time=now;
        if (done) this.motion=null;
    }
    setPoints(points) {
        const low = [Infinity,Infinity,Infinity], high = [-Infinity,-Infinity,-Infinity];
        for (const point of points) for (let axis=0;axis<3;axis++) {
            low[axis]=Math.min(low[axis],point[axis]); high[axis]=Math.max(high[axis],point[axis]);
        }
        const center = this.sphere ? [0,0,0] : low.map((v,i) => .5*v + .5*high[i]);
        this.points = points.map(point => point.map((v,i) => v-center[i]));
        this.radius = this.sphere ? 1 : this.points.reduce((r,p) => Math.max(r,Math.hypot(...p)),0) || 1;
        this.reset();
    }
    reset() {
        this.motion=null;
        this.right=[0,1,0]; this.up=[0,0,1]; this.back=[1,0,0];
        this.rotateAxes('back','right',.42);
        this.rotateAxes('back','up',.22);
        this.focus=[0,0,0]; this.zoom=1;
        this.schedule();
    }
    schedule() {
        if (!this.frame) this.frame=requestAnimationFrame(now => {
            this.frame=0;
            if (this.motion) this.advancePinch(now);
            this.render();
            if (this.motion) this.schedule();
        });
    }
    render() {
        const canvas = this.canvas, w=canvas.clientWidth, h=canvas.clientHeight;
        if (!w || !h) return;
        if (canvas.width!==w || canvas.height!==h) { canvas.width=w; canvas.height=h; }
        const dot=(a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
        const scale=this.scale(), modelScale=scale/this.radius;
        const cx=w/2-scale*dot(this.focus,this.right), cy=h/2+scale*dot(this.focus,this.up);
        this.screen=this.points.map(point => [
            cx+modelScale*dot(point,this.right),cy-modelScale*dot(point,this.up),modelScale*dot(point,this.back)
        ]);
        if (this.sphere) this.drawSphere(cx,cy,scale);
        else this.drawSurface(w,h);
        this.ctx.fillStyle='#28444f';
        this.ctx.beginPath();
        for (const i of this.visible) {
            const [x,y]=this.screen[i];
            this.ctx.moveTo(x+1.65,y); this.ctx.arc(x,y,1.65,0,2*Math.PI);
        }
        this.ctx.fill();
        // Cache the mesh so selecting a control only repaints the marker.
        this.background=this.ctx.getImageData(0,0,w,h);
        this.highlight(false);
    }
    drawSphere(cx,cy,radius) {
        const ctx=this.ctx;
        ctx.fillStyle='white'; ctx.fillRect(0,0,this.canvas.width,this.canvas.height);
        const light=ctx.createRadialGradient(cx-.32*radius,cy-.37*radius,0,cx,cy,radius);
        light.addColorStop(0,'#edf6f7'); light.addColorStop(.78,'#c6dfe5'); light.addColorStop(1,'#9bbfc9');
        ctx.fillStyle=light; ctx.beginPath(); ctx.arc(cx,cy,radius,0,2*Math.PI); ctx.fill();
        ctx.strokeStyle='#65909e'; ctx.lineWidth=.8; ctx.beginPath();
        // Draw each shared edge once. Normalize chord samples onto its great-circle arc.
        for (const face of model.faces) for (let k=0;k<3;k++) {
            const i=face[k], j=face[(k+1)%3];
            if (i>j) continue;
            const a=this.screen[i], b=this.screen[j];
            if (a[2]<0 && b[2]<0) continue;
            const start=a[2]<0 ? a[2]/(a[2]-b[2]) : 0;
            const end=b[2]<0 ? a[2]/(a[2]-b[2]) : 1;
            const steps=Math.max(1,Math.ceil(Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])/18));
            for (let step=0;step<=steps;step++) {
                const t=start+(end-start)*step/steps, z=(1-t)*a[2]+t*b[2];
                const x=(1-t)*a[0]+t*b[0]-cx, y=(1-t)*a[1]+t*b[1]-cy;
                const factor=radius/Math.hypot(x,y,z);
                if (step) ctx.lineTo(cx+factor*x,cy+factor*y);
                else ctx.moveTo(cx+factor*x,cy+factor*y);
            }
        }
        ctx.stroke();
        this.visible=[];
        for (let i=0;i<this.screen.length;i++) if (this.screen[i][2]>=0) this.visible.push(i);
    }
    drawSurface(w,h) {
        if (!this.surfaceImage || this.surfaceImage.width!==w || this.surfaceImage.height!==h) {
            this.surfaceImage=this.ctx.createImageData(w,h);
            this.surfaceDepth=new Float64Array(w*h);
        }
        const image=this.surfaceImage, pixels=image.data, depth=this.surfaceDepth;
        depth.fill(-Infinity);
        pixels.fill(255);
        for (const face of model.faces) {
            const [a,b,c]=face.map(i => this.screen[i]);
            const dx1=b[0]-a[0], dy1=b[1]-a[1], dx2=c[0]-a[0], dy2=c[1]-a[1];
            const det=dx1*dy2-dy1*dx2;
            if (Math.abs(det)<1e-10) continue;
            const dz1=b[2]-a[2], dz2=c[2]-a[2];
            const nx=dy1*dz2-dz1*dy2, ny=dz1*dx2-dx1*dz2;
            const shade=.70+.30*Math.abs((.25*nx-.35*ny+.90*det)/Math.hypot(nx,ny,det));
            const fill=[172,212,193].map(v => Math.round(v*shade));
            const lengths=[Math.hypot(dx2,dy2),Math.hypot(dx1,dy1),Math.hypot(dx1-dx2,dy1-dy2)];
            const edges=lengths.map(v => .63*v/Math.abs(det));
            const x0=Math.max(0,Math.floor(Math.min(a[0],b[0],c[0]))), x1=Math.min(w-1,Math.ceil(Math.max(a[0],b[0],c[0])));
            const y0=Math.max(0,Math.floor(Math.min(a[1],b[1],c[1]))), y1=Math.min(h-1,Math.ceil(Math.max(a[1],b[1],c[1])));
            for (let y=y0;y<=y1;y++) for (let x=x0;x<=x1;x++) {
                const px=x+.5-a[0], py=y+.5-a[1];
                const u=(px*dy2-py*dx2)/det, v=(dx1*py-dy1*px)/det, t=1-u-v;
                if (u<0 || v<0 || t<0) continue;
                const z=a[2]+u*dz1+v*dz2, pixel=y*w+x;
                if (z<depth[pixel]) continue;
                depth[pixel]=z;
                const wire=u<edges[0] || v<edges[1] || t<edges[2];
                for (let channel=0;channel<3;channel++) pixels[4*pixel+channel]=wire ? fill[channel]*.66 : fill[channel];
            }
        }
        this.ctx.putImageData(image,0,0);
        this.visible = [];
        for (const [i,[x,y,z]] of this.screen.entries()) {
            const px=Math.floor(x), py=Math.floor(y);
            if (px<0 || px>=w || py<0 || py>=h || z+.9<depth[py*w+px]) continue;
            this.visible.push(i);
        }
    }
    highlight(restore=true) {
        if (!this.background) return;
        if (restore) this.ctx.putImageData(this.background,0,0);
        if (selected<0) return;
        const [x,y]=this.screen[selected];
        this.ctx.beginPath(); this.ctx.arc(x,y,6,0,2*Math.PI);
        this.ctx.fillStyle='#da2844'; this.ctx.fill();
        this.ctx.lineWidth=2; this.ctx.strokeStyle='white'; this.ctx.stroke();
    }
    pick(x,y) {
        if (!this.visible) return;
        let best=-1, distance=8*8;
        for (const i of this.visible) {
            const point=this.screen[i], d=(point[0]-x)**2+(point[1]-y)**2;
            if (d<distance || (d===distance && best>=0 && point[2]>this.screen[best][2])) { distance=d; best=i; }
        }
        if (best>=0) selectPoint(best);
    }
}
const views=[new MeshView(document.querySelector('#sphere'),model.reference,true),
             new MeshView(document.querySelector('#physical'),model.controls,false)];
mode.onchange=() => views[1].setPoints(model[mode.value]);
indexInput.oninput=() => { if (!indexInput.value || indexInput.validity.valid) selectPoint(indexInput.valueAsNumber); };
document.querySelector('#reset').onclick=() => views.forEach(view => view.reset());
</script></body></html>
)CPGEO";
} // namespace cpgeo::detail
