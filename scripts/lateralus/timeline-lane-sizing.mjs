// Keep SVG gestures in authored coordinates when the timeline changes screen height.
function geometry(svg){const rect=svg.getBoundingClientRect(),style=getComputedStyle(svg),top=parseFloat(style.borderTopWidth)||0,bottom=parseFloat(style.borderBottomWidth)||0,height=svg.viewBox.baseVal.height||Number(svg.getAttribute('height'));return {rect,top,contentHeight:rect.height-top-bottom,height}}
export function logicalY(svg,clientY){const {rect,top,contentHeight,height}=geometry(svg);return (clientY-rect.top-top)*height/contentHeight}
export function logicalDeltaY(svg,delta){const {contentHeight,height}=geometry(svg);return delta*height/contentHeight}

export function sizeTimelineLanes(grid,verticalScale){
 for(const row of grid.querySelectorAll('tr[data-group]')){
  const cell=row.querySelector(':scope > td[colspan]'),svg=cell?.querySelector(':scope > svg');
  if(svg){
   const width=Number(svg.getAttribute('width')),height=Number(svg.getAttribute('height')),base=parseFloat(cell.style.height)||height;
   if(Number.isFinite(width)&&width>0&&Number.isFinite(height)&&height>0&&Number.isFinite(base)&&base>0){
    svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.setAttribute('preserveAspectRatio','none');
    cell.style.setProperty('height',`${base*verticalScale}px`,'important');svg.style.setProperty('height',`${base*verticalScale}px`,'important');svg.style.display='block';
   }
  }
  const th=row.querySelector(':scope > th');if(!th||th.querySelector(':scope > .lane-label-content'))continue;
  const content=document.createElement('div');content.className='lane-label-content';while(th.firstChild)content.append(th.firstChild);th.append(content);
 }
}
