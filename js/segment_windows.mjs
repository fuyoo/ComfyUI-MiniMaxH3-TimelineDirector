// Shared, frame-based timeline geometry; also exercised without a browser.
export const FPS = 24;
export const MAX_LENGTH = 3592;
export function alignedLength(frames, minimum = 5) {
  const lower = 5 + 17 * Math.max(0, Math.ceil((minimum - 5) / 17));
  return Math.min(MAX_LENGTH, Math.max(lower, 5 + 17 * Math.max(0, Math.round((frames - 5) / 17))));
}
export function nearestOverlap(frames, maximum) {
  const choices = [0, 1, ...Array.from({length:Math.max(0, Math.floor((maximum - 5) / 17) + 1)}, (_,i)=>5+17*i)]
    .filter(n=>n<=maximum);
  return choices.reduce((best,n)=>Math.abs(n-frames)<Math.abs(best-frames)?n:best,0);
}
export function createWindows(previous, count, defaultFrames) {
  const result=[];
  for(let i=0;i<count;i++) {
    const old=previous[i]||{}, prev=result[i-1];
    const length=alignedLength(Number.isInteger(old.endFrame)?old.endFrame-old.startFrame:defaultFrames);
    const overlap=prev?nearestOverlap(Number.isInteger(old.startFrame)?prev.endFrame-old.startFrame:39,Math.min(length,prev.endFrame-prev.startFrame)-1):0;
    // Re-windowing keeps a dragged head offset instead of snapping it back to
    // zero, so changing the segment count does not undo the plan's placement.
    const start=prev?prev.endFrame-overlap:Math.max(0,Number.isInteger(old.startFrame)?old.startFrame:0);
    result.push({...old, images:[...(old.images||[])],audios:[...(old.audios||[])],prompt:old.prompt||"",startFrame:start,endFrame:start+length});
  }
  return result;
}
// Resolve which GEN window a press on the timeline belongs to.  Windows paint
// above the clip lanes, so the hit test must not depend on what is painted
// underneath; the active window wins a seam it shares with its neighbour.
export function windowIndexAt(windows, time, activeIndex = 0, epsilon = 1e-6) {
  const hit = index => {
    const w = windows?.[index];
    if (!w) return -1;
    return time >= w.startFrame / FPS - epsilon && time <= w.endFrame / FPS + epsilon ? index : -1;
  };
  const active = hit(activeIndex);
  if (active >= 0) return active;
  for (let i = 0; i < (windows?.length || 0); i++) {
    const found = hit(i);
    if (found >= 0) return found;
  }
  return -1;
}
export function editWindow(windows, index, mode, frame) {
  const result=windows.map(s=>({...s})), s=result[index], prev=result[index-1], next=result[index+1];
  if(!s)return result;
  const oldStart=s.startFrame, oldEnd=s.endFrame, oldLength=oldEnd-oldStart;
  const outgoing=next?s.endFrame-next.startFrame:0;
  if(!prev){
    // Nothing precedes the first window, so dragging it cannot change a seam
    // overlap like it does further down the chain; instead it slides the whole
    // plan along the timeline.  The backend accepts a first window that starts
    // after zero and samples reference clips from that shifted point, so this
    // stays a real edit rather than a cosmetic one.
    if(mode==='move'){
      const delta=Math.max(-oldStart,Math.round(frame)-oldStart);
      for(const w of result){w.startFrame+=delta;w.endFrame+=delta;}
      return result;
    }
    if(mode==='left'){
      // The end frame stays on the seam shared with the next window, so the
      // chain below is not dragged along; only the head's own length changes.
      // The start may not pass the next window's start, and the length must
      // stay 5 + 17*n like every other window.
      const floor=next?Math.max(5,oldEnd-Math.max(0,next.startFrame-1)):5;
      let length=alignedLength(oldEnd-Math.round(frame),floor);
      if(length>oldEnd)length=Math.max(5,5+17*Math.floor((oldEnd-5)/17));
      s.startFrame=oldEnd-length;
      s.endFrame=oldEnd;
      return result;
    }
  }
  if(mode==='move'||mode==='left') {
    const incoming=prev?nearestOverlap(prev.endFrame-Math.round(frame),Math.min(prev.endFrame-prev.startFrame,oldLength)-1):0;
    s.startFrame=prev?prev.endFrame-incoming:0;
    const length=mode==='move'?oldLength:alignedLength(oldEnd-s.startFrame,Math.max(incoming,outgoing)+1);
    s.endFrame=s.startFrame+length;
  } else {
    const incoming=prev?prev.endFrame-s.startFrame:0;
    s.endFrame=s.startFrame+alignedLength(Math.round(frame)-s.startFrame,Math.max(incoming,outgoing)+1);
  }
  // Ripple subsequent windows to preserve their lengths and existing seam overlaps.
  const delta=s.endFrame-oldEnd;
  for(let i=index+1;i<result.length;i++){result[i].startFrame+=delta;result[i].endFrame+=delta;}
  return result;
}
