'use strict'

const $ = id => document.getElementById(id)
const movie = $('movie')
const rate = 21477272 / 357366
const maxLight = 187 * 64
const pad = n => String(n).padStart(2, '0')
function stamp(seconds) {
  const sec = Math.max(0, Math.floor(seconds))
  return pad(Math.floor(sec/60)) + ':' + pad(sec%60)
}
const names = ['Boot & menus', 'Sand Dunes', 'Bubble Field', 'Rock Tunnel', 'Stone Sentinels',
  'Fire Dragons', 'Living Vines', 'Speed Maze', 'Boss Rush', 'The Fortress', 'The Overmind', 'Credits']
const notes = [
  'Snes9x starts from power-on. Fixed Start and A presses select the menus. The first network takes control when an enemy appears ahead.',
  'The ship needs room to dodge and a clear line of fire. The green square tracks the brightness that triggers the next network.',
  'Bubbles occupy whole lanes. The actor receives nearby objects and their movement, while the visual cue controls the handoff.',
  'A clear shot can lead straight into rock. Training checked that each move left the ship alive beyond the planned switch.',
  'Stone faces launch rings into the open lane. Watch the ship make small vertical corrections while keeping its shots moving forward.',
  'The upper and lower walls flare into the flight path. The controller has to leave enough room for a change of direction.',
  'Thorny vines reach in from both walls. A gap that looks clear now can close by the time the fighter arrives.',
  'The corridors turn sharply. Shortening practice to 12 decisions plus 10 more for a survival check helped the ship get through.',
  'Successive bosses change the safe firing lane. Each handoff here was triggered by a patch becoming brighter.',
  'In practice the ship reached a dead end. Reopening about 16 seconds of the approach let PPO learn a different way in.',
  'Claws and projectiles share a narrow tunnel. The ship earns its last points before the game actually signals the end.',
  'All ten stages cleared with eight spare lives. The last network releases the controls. The game advances through the credits on its own.'
]
// Observations about pictured events. Bounds count completed four-frame decisions.
const moments = [
 [0,220,'Look for the first wave. Direction, B for shots, Y for missiles and A for upgrades are chosen independently every four frames.'],
 [770,984,'A sand serpent curves into the lane. At the left edge the ship can still move vertically while firing across the screen.'],
 [2050,2210,'The jaws close over the center. The fighter stays near the back and adjusts its height as the mouth opens.'],
 [4080,4300,'The green and blue bubbles leave uneven gaps. Watch the ship descend along the left edge as they drift past.'],
 [5210,5400,'The transparent enemy surrounds a bright core. The small green square is a timing cue and can fall far from that target.'],
 [7770,7980,'The rock closes in from the right. The ship moves forward to change its angle before the next part of the tunnel.'],
 [9630,9790,'Twin beams cut off the upper and lower lanes. The fighter stays between them and continues firing.'],
 [13491,13663,'Look just ahead of the ship. A flash lifts one tile to 75% brightness, past its 48% threshold. Network 320 takes over and moves right.'],
 [14260,14415,'Two massive stone profiles face each other. The pilot must go between them, away from the uneven ceiling and floor.'],
 [17260,17400,'The two fire serpents bend across the screen. Watch the fighter descend as their necks rise from the lower edge.'],
 [20270,20415,'Tendrils reach from opposite sides. Watch the small movements back toward the left while the laser stays horizontal.'],
 [21970,22130,'The plant bends across the left half of the tunnel. The ship climbs toward the ceiling, leaving space below it.'],
 [23355,23550,'At this bend the ship pulls sharply left at nearly constant height. This is where a longer training exercise had stalled.'],
 [23965,24065,'The bright hull covers the right side. Watch the player line up near the upper rail, above the cluster of blue lenses.'],
 [24940,25065,'In a separate test, a four-frame delay here still worked. The previous button combination was exactly the one due next.'],
 [25285,25440,'The segmented arms sweep toward the fighter. A side-to-side change can matter as much as the distance to the glowing core.'],
 [30120,30455,'The player pushes to the far right, then climbs. Practice had to start earlier to find an approach that survived these gates.'],
 [33340,33535,'Two walkers sweep the passage. The fighter threads a narrow space above the bodies as their long legs shift.'],
 [35432,35600,'The small claws extend well beyond the central body. The ship alternates vertical movements while keeping the laser active.'],
 [37100,37310,'The score already reads 391,400. The final chamber is still active. A victory needs the transition to the ending, not just a high score.'],
 [37740,37891,'The last passage is almost over. The independent audit checks the game transition and the absence of a death on every frame.']
]
const previewText = $('comment').textContent
const clipLink = 'https://github.com/speccy88/gradius-iii-ppo/releases/download/v1.0.0/'
let trace, cuts, entries=[], full=true, preview=true, enabled=true
let active=-1, lastDraw='', lastDescription='', targetTime=null, total=162913/rate
let frameToken=null, buffering=0
const bars = Array.from({length:60},()=>{let b=document.createElement('b');$('columns').append(b);return b})
const root = document.querySelector('.bar')
const renderTime = sec => {
  $('now').textContent = stamp(sec)
  $('seek').value = sec
  $('seek').setAttribute('aria-valuetext', stamp(sec)+' of '+stamp(Math.round(total)))
  root.style.setProperty('--played',(sec/total*100)+'%')
}
function direction(mask) {
  const arrows={0:'•',16:'↑',32:'↓',64:'←',128:'→',80:'↖',144:'↗',96:'↙',160:'↘'}
  return [arrows[mask & 240],mask&1?'B':'',mask&2?'Y':'',mask&256?'A':''].filter(Boolean).join(' ')
}
function locate(array, frame) {
  let lo=0, hi=array.length
  while(lo<hi){const mid=(lo+hi)>>1; if(array[mid][0]<=frame)lo=mid+1;else hi=mid}
  return Math.max(0,lo-1)
}
function firstExit(step) {
  let lo=0, hi=trace.exits.length
  while(lo<hi){const mid=(lo+hi)>>1;if(trace.exits[mid][0]<step)lo=mid+1;else hi=mid}
  return lo
}
function showChapter(index, userSeek=false) {
  if (index===active) return
  active=index
  const stage=entries[index].stage
  $('stage').textContent=stage===0?'▶':stage===11?'✓':pad(stage)
  $('title').textContent=entries[index].label
  const container=$('chapters')
  for (const [i,btn] of Array.from(container.children).entries()) btn.setAttribute('aria-current',String(i===index))
  const button=container.children[index]
  if(button && !userSeek) {
    const row=button.getBoundingClientRect(), box=container.getBoundingClientRect()
    if(row.top < box.top || row.bottom > box.bottom || preview) {
      container.scrollTop+=row.top-box.top
    }
  }
}
function updateNote(stage,step) {
  const special=moments.find(([a,b])=>step>=a&&step<=b)
  const line=!enabled ? 'Annotations are off. The recording continues without the input display, visual cue and synchronized notes.' :
    preview ? previewText : stage===11||stage===0 ? notes[stage] : special?.[2] || notes[stage]
  if(line!==lastDescription){$('comment').textContent=line;lastDescription=line}
}
function render(sec=movie.currentTime, userSeek=false, exact=false) {
  if(!trace||!entries.length)return
  if(preview)sec=0
  const n=Math.max(0,Math.min(Math.round(total*rate)-1, exact?Math.round(sec*rate):Math.floor(sec*rate+0.0005)))
  const cut=full?0:locate(cuts,n)
  const f=full?n:cuts[cut][1]+n-cuts[cut][0]
  const chapter=preview && full ? 1 : full ? locate(stageFrames,f) : cut
  const stage=entries[chapter].stage
  showChapter(chapter,userSeek)
  const elapsed=f-trace.boot, step=Math.floor(elapsed/4)+1
  const on=step>0 && step<=trace.data.length
  const key=[step,chapter,preview,enabled,elapsed%4===3].join('/')
  renderTime(sec)
  if(key===lastDraw)return
  lastDraw=key
  updateNote(stage,step)
  $('skip').hidden=preview||stage!==0
  $('meter').hidden=!enabled||(!on&&!preview)
  $('tile').hidden=$('overlay').hidden=preview||!on||!enabled
  $('detail').textContent=enabled && on && !preview?trace.data[step-1][3].toLocaleString('en-US')+' pts':''
  if(!enabled)return
  const marker=$('threshold')
  if(preview){
    // The overview is a real measurement from each exit of the opening stage.
    bars.forEach((b,i)=>{b.style.height=100*trace.data[trace.exits[i][0]-1][4]/maxLight+'%';b.style.background='#8398ad'})
    marker.style.cssText='height:100%;width:3px;bottom:0;left:32%;'
    $('legend').textContent='Visual cue'
    $('meter').title='First stage · brightness at each handoff. The marker locates the poster scene.'
    return
  }
  if(!on)return
  const k=firstExit(step), [,tile,sign,threshold]=trace.exits[k]
  const previous=k===0 ? 0:trace.exits[k-1][0]
  const completed=Math.floor((elapsed+1)/4)
  const level=50*threshold/maxLight
  const hasValue=completed>previous
  const bright=hasValue?100*trace.data[completed-1][4]/maxLight:0
  $('tile').style.left=(tile%32)/32*100+'%'
  $('tile').style.top=Math.floor(tile/32)/28*100+'%'
  $('network').textContent='Network '+(k+1).toLocaleString('en-US')
  $('buttons').textContent=direction(trace.data[step-1][0])
  bars.forEach((b,i)=>{
    const t=completed-60+i
    b.style.height=(t>=previous?100*trace.data[t][4]/maxLight:0)+'%'
    b.style.background=t<previous?'#354557':'#70e1cf'
  })
  marker.style.cssText='bottom:'+level+'%;'
  $('legend').textContent=(hasValue?Math.round(bright)+'%':'…')+(sign===1?' ↑ ':' ↓ ')+Math.round(level)+'%'
  $('meter').title='Tile brightness · switch '+(sign===1?'above ':'below ')+level.toFixed(1)+'% · measurements every four frames'
}
let stageFrames=[]
function buildChapters() {
  active=-1
  lastDraw=''
  const ch=$('chapters'),ticks=$('ticks')
  ch.replaceChildren();ticks.replaceChildren()
  entries=full ? trace.chapters.map(([ms,step],stage)=>({
    label:names[stage],stage,time:stage===0?0:(trace.boot+step*4)/rate
  })) : cuts.map(([local,start,count,stage],i)=>({
    label:i===10?'Final escape':names[stage],stage,time:local/rate
  }))
  stageFrames=entries.map((e,i)=>[Math.round(e.time*rate),i])
  entries.forEach(({stage,label,time},i)=>{
    const row=document.createElement('button')
    row.className='chapter'
    row.setAttribute('aria-label',label+' at '+stamp(time))
    const thumb=document.createElement('img')
    thumb.src='images/stage'+stage+'.png'
    thumb.alt=''
    const num=document.createElement('strong')
    num.textContent=stage===0?'▶':stage===11?'✓':pad(stage)
    const name=document.createElement('span')
    name.textContent=label
    const t=document.createElement('time')
    t.textContent=stamp(time)
    row.append(thumb,num,name,t)
    row.addEventListener('click',()=>jump(time,true,true))
    ch.append(row)
    if(i!==0){
      const tick=document.createElement('i')
      tick.style.left=time/total*100+'%'
      ticks.append(tick)
    }
  })
  $('duration').textContent=stamp(Math.round(total))
  $('seek').max=total
  render()
}
function playerState() {
  const paused=movie.paused||movie.ended
  $('toggle').setAttribute('aria-label', paused?'Play':'Pause')
  $('toggle').querySelector('use').setAttribute('href',paused?'#triangle':'#pause')
  $('cover').hidden=!paused||(!preview&&!movie.ended)
}
function errorMessage(message){$('status').textContent=message;$('status').hidden=!message}
function play() {
  preview=false
  errorMessage('')
  movie.play().catch(err=>{if(err.name!=='AbortError')errorMessage('Select Play again or download the recording below.')})
  playerState()
}
function toggle(){if(movie.paused){if(movie.ended)movie.currentTime=0;play()}else movie.pause()}
function jump(sec,autoplay=false,userSeek=false){
  preview=false
  const safe=Math.max(0,Math.min(total-.001,sec+.00001))
  if(movie.readyState>=1)movie.currentTime=safe
  else targetTime=safe
  render(safe,userSeek)
  if(autoplay)play()
  playerState()
}
function changeMode(next){
  if(full===next)return
  movie.pause()
  full=next
  preview=true
  targetTime=null
  total=(full?trace.frames:cuts.at(-1)[0]+cuts.at(-1)[2])/rate
  $('all').setAttribute('aria-pressed',String(full))
  $('short').setAttribute('aria-pressed',String(!full))
  movie.poster=full?'images/poster.png':'images/short.png'
  movie.src=full?'media/run.mp4':'media/highlights.mp4'
  movie.setAttribute('aria-label',full?'Silent recording from power-on through the credits.':'Silent excerpts from all ten stages and the ending.')
  movie.load()
  $('download').href=clipLink+(full?'Gradius-III-reperes.mp4':'Gradius-III-highlights.mp4')
  $('download').firstChild.textContent=full?'Download full run ':'Download highlights '
  errorMessage('')
  buildChapters()
  playerState()
}
function fullscreen(){
  const el=$('player')
  if(document.fullscreenElement)document.exitFullscreen()
  else if(el.requestFullscreen)el.requestFullscreen().catch(()=>movie.webkitEnterFullscreen?.())
  else if(movie.webkitEnterFullscreen)movie.webkitEnterFullscreen()
}
function sync(){
  if(!movie.requestVideoFrameCallback)return
  frameToken=movie.requestVideoFrameCallback((_,meta)=>{
    if(!preview&&!movie.seeking)render(meta.mediaTime,false,true)
    sync()
  })
}
async function setup(){
  const get=async file=>{const res=await fetch('media/'+file+'.json');if(!res.ok)throw Error(file);return res.json()}
  ;[trace,cuts]=await Promise.all([get('trace'),get('cuts')])
  movie.controls=false
  $('controls').hidden=false
  $('toggle').onclick=$('cover').onclick=movie.onclick=toggle
  $('fullscreen').onclick=fullscreen
  $('speed').onchange=e=>{movie.defaultPlaybackRate=movie.playbackRate=Number(e.target.value)}
  $('all').onclick=()=>changeMode(true)
  $('short').onclick=()=>changeMode(false)
  $('skip').onclick=()=>jump(trace.boot/rate,true)
  $('switch').onclick=()=>{enabled=!enabled;$('switch').setAttribute('aria-checked',String(enabled));render()}
  $('seek').oninput=e=>jump(+e.target.value)
  movie.addEventListener('loadedmetadata',()=>{
    if(targetTime!==null){movie.currentTime=targetTime;targetTime=null}
    movie.playbackRate=Number($('speed').value)
    if(frameToken!==null && movie.cancelVideoFrameCallback)movie.cancelVideoFrameCallback(frameToken)
    sync()
  })
  movie.addEventListener('play',()=>{preview=false;playerState();render()})
  movie.addEventListener('pause',()=>{playerState();render()})
  movie.addEventListener('ended',()=>{playerState();render(total)})
  movie.addEventListener('seeked',()=>render())
  movie.addEventListener('timeupdate',()=>{if(!movie.requestVideoFrameCallback||movie.paused)render()})
  movie.addEventListener('error',()=>errorMessage('Video unavailable. Try the download link below.'))
  movie.addEventListener('waiting',()=>{
    clearTimeout(buffering)
    buffering=setTimeout(()=>{if(movie.readyState<3&&!movie.paused)errorMessage('Loading video…')},800)
  })
  movie.addEventListener('playing',()=>{clearTimeout(buffering);errorMessage('')})
  document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.shiftKey||e.target.closest('input,select,button,a'))return
    if(e.code==='Space'){e.preventDefault();toggle()}
    if(e.code==='ArrowRight'||e.code==='ArrowLeft'){e.preventDefault();jump(movie.currentTime+(e.code==='ArrowRight'?5:-5))}
    if(e.code==='KeyF')fullscreen()
  })
  buildChapters()
  playerState()
  if(movie.readyState>=1)sync()
  const params=new URLSearchParams(location.search)
  const s=Number(params.get('step')), chapter=Number(params.get('stage'))
  if(params.get('view')==='highlights')changeMode(false)
  else if(Number.isInteger(s)&&s>0&&s<=trace.data.length)jump((trace.boot+4*s-.8)/rate)
  else if(Number.isInteger(chapter)&&chapter>0&&chapter<=11)jump(entries[chapter].time)
}
setup().catch(()=>{movie.controls=true;$('controls').hidden=true;$('cover').hidden=true;$('comment').textContent='The video is available with standard controls. Reload to try the synchronized annotations again.'})
