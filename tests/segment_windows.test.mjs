import assert from 'node:assert/strict';
import {createWindows,editWindow,alignedLength,windowIndexAt} from '../js/segment_windows.mjs';
function valid(w){
  // The chain head may sit after zero: dragging it slides the whole plan.
  assert(w[0].startFrame>=0);
  w.forEach((s,i)=>{
    const length=s.endFrame-s.startFrame;
    assert(length>=5&&length<=3609&&(length-5)%17===0);
    if(i){const p=w[i-1],o=p.endFrame-s.startFrame;
      assert(s.startFrame>p.startFrame&&s.endFrame>p.endFrame);
      assert(o>=0&&o<Math.min(length,p.endFrame-p.startFrame));
      assert(o===0||o===1||(o>=5&&(o-5)%17===0));
    }
  });
}
let w=createWindows([],4,243); valid(w);
assert.deepEqual(w.map(s=>s.startFrame),[0,204,408,612]);
w=editWindow(w,1,'move',w[0].endFrame);valid(w);
assert.equal(w[1].startFrame,w[0].endFrame);
// Dragging the first window must move something: it slides the entire plan and
// keeps every seam and length intact, which is what the timeline shows.
const head=createWindows([],3,243);
const shifted=editWindow(head,0,'move',head[0].startFrame+480);
assert.deepEqual(shifted.map(s=>s.startFrame),head.map(s=>s.startFrame+480));
assert.deepEqual(shifted.map(s=>s.endFrame-s.startFrame),head.map(s=>s.endFrame-s.startFrame));
assert.equal(editWindow(shifted,0,'move',-50)[0].startFrame,0);
const single=createWindows([],1,192);
const movedSingle=editWindow(single,0,'move',300);
assert.equal(movedSingle[0].startFrame,300);
assert.equal(movedSingle[0].endFrame,492);
// Trimming the head keeps the shared end frame and quantizes the length.
const trimmedHead=editWindow(single,0,'left',96);
assert.equal(trimmedHead[0].endFrame,192);
assert.equal(trimmedHead[0].startFrame,102);
const durations=w.map(s=>s.endFrame-s.startFrame);
w=editWindow(w,1,'right',w[1].endFrame+100);valid(w);
assert.equal(w[2].endFrame-w[2].startFrame,durations[2]);
let seed=123;
for(let i=0;i<3000;i++){
  seed=(Math.imul(seed,1664525)+1013904223)>>>0;
  const index=seed%4, mode=['move','left','right'][(seed>>>3)%3];
  w=editWindow(w,index,mode,(seed%20000)-1000);valid(w);
}
assert.equal(createWindows(w,0,243).length,0);
assert.equal(alignedLength(360),362);
// Pressing the timeline has to resolve to a window even when a reference clip
// is painted underneath the translucent fill; a shared seam keeps the window
// that is already active.
const hitChain=createWindows([],3,243);
assert.equal(windowIndexAt(hitChain,15,0),1);
assert.equal(windowIndexAt(hitChain,9,0),0);
assert.equal(windowIndexAt(hitChain,9,1),1);
assert.equal(windowIndexAt(hitChain,hitChain[2].endFrame/24+1,0),-1);
assert.equal(windowIndexAt(hitChain,-1,0),-1);
assert.equal(windowIndexAt([],0,0),-1);
assert.equal(windowIndexAt(createWindows([],1,192),0,0),0);
console.log('segment window geometry: PASS');
