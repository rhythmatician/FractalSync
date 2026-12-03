// Derive an opt-in audition from the evidence-preserving rehearsal page.
// Never edit the captured HTML or its hash manifest. Match each anchor once;
// fail visibly if the upstream page changes instead of silently losing edits.
export function trajectoryRehearsalPage(source) {
  let page=source.replace(/\r\n/g,'\n');
  const patches=[
  [
    "</style>",
    "#trajectory-panel{margin-top:.8rem;padding:.75rem;border:1px solid #37465f;border-radius:5px}\n#trajectory-panel p{margin:.2rem 0 .55rem}\n#trajectory-status{display:block;margin-top:.55rem;color:#a5b9d1}\n</style>"
  ],
  [
    "<section id=\"annotation-panel\"",
    "<section id=\"trajectory-panel\" aria-label=\"Continuous seed path audition\">\n  <p>Continuous seed path: audition a separate path for the Julia parameter. Camera and presentation keep the current recorded or editor preview.</p>\n  <label>Load path <input id=\"continuous-seed-file\" type=\"file\" accept=\".json,application/json\"></label>\n  <button id=\"restore-recorded-seed\" disabled>Restore recorded replay</button>\n  <p>Pause playback to load or restore a path. Seeking starts a new audition position.</p>\n  <output id=\"trajectory-status\" aria-live=\"polite\">Recorded replay</output>\n</section>\n<section id=\"annotation-panel\""
  ],
  [
    "import {JuliaRenderer} from '/src/lib/juliaRenderer.ts';",
    "import {JuliaRenderer} from '/src/lib/juliaRenderer.ts';\nimport {ContinuousSeedPath} from '/src/lib/trajectory.ts';"
  ],
  [
    "  const backgroundToggle=document.querySelector('#chorus-background');",
    "  const trajectoryFile=document.querySelector('#continuous-seed-file');\n  const restoreRecorded=document.querySelector('#restore-recorded-seed');\n  const trajectoryStatus=document.querySelector('#trajectory-status');\n  let seedPath=null,trajectoryLoading=false,trajectoryRequest=0;\n  const updateTrajectoryControls=()=>{\n    trajectoryFile.disabled=!audio.paused||trajectoryLoading;\n    restoreRecorded.disabled=!audio.paused||trajectoryLoading||seedPath===null;\n  };\n  audio.addEventListener('play',updateTrajectoryControls);\n  audio.addEventListener('pause',updateTrajectoryControls);\n  let editorPreview=false;\n  const backgroundToggle=document.querySelector('#chorus-background');"
  ],
  [
    "    if(k===previous)return;\n",
    "    if(k===previous&&!seedPath)return;\n    let seedJet;\n    if(seedPath){\n      try{seedJet=seedPath.sample(t);}\n      catch(error){\n        audio.pause();\n        trajectoryStatus.value='Path evaluation stopped: '+error.message;\n        return;\n      }\n    }\n"
  ],
  [
    "juliaSeed:{real,imag},viewCenter:",
    "juliaSeed:seedJet?{real:seedJet[0],imag:seedJet[1]}:{real,imag},viewCenter:"
  ],
  [
    "  backgroundToggle.addEventListener('change'",
    "  trajectoryFile.addEventListener('change',async()=>{\n    const file=trajectoryFile.files?.[0];\n    if(!file)return;\n    if(!audio.paused){\n      trajectoryStatus.value='Pause playback before loading a path.';\n      trajectoryFile.value='';\n      return;\n    }\n    const request=++trajectoryRequest;\n    trajectoryLoading=true;\n    updateTrajectoryControls();\n    let candidate=null;\n    try{\n      candidate=await ContinuousSeedPath.load(await file.text(),audio.currentTime);\n      if(request!==trajectoryRequest)return;\n      if(!audio.paused)throw Error('Playback resumed. Pause and load the path again.');\n      // Loading is an explicit offline initialization, never a live retarget.\n      // Evaluate after asynchronous loading in case the paused playhead moved.\n      candidate.sample(audio.currentTime);\n      const oldPath=seedPath;\n      seedPath=candidate;\n      candidate=null;\n      oldPath?.free();\n      trajectoryStatus.value=file.name+' ('+seedPath.version+')';\n      previous=-1;\n      clearEcho();\n      draw();\n    }catch(error){\n      if(request===trajectoryRequest)trajectoryStatus.value='Path not loaded: '+error.message;\n    }finally{\n      candidate?.free();\n      if(request===trajectoryRequest){\n        trajectoryLoading=false;\n        trajectoryFile.value='';\n        updateTrajectoryControls();\n      }\n    }\n  });\n  restoreRecorded.addEventListener('click',()=>{\n    if(!audio.paused||trajectoryLoading)return;\n    ++trajectoryRequest;\n    seedPath?.free();\n    seedPath=null;\n    trajectoryStatus.value=editorPreview?'Editor preview':'Recorded replay';\n    updateTrajectoryControls();\n    previous=-1;\n    clearEcho();\n    draw();\n  });\n  window.addEventListener('pagehide',event=>{\n    if(event.persisted)return;\n    ++trajectoryRequest;\n    seedPath?.free();\n    seedPath=null;\n  });\n  updateTrajectoryControls();\n  backgroundToggle.addEventListener('change'"
  ],
  [
    "    score=next;previous=-1;clearEcho();draw();",
    "    score=next;editorPreview=true;if(!seedPath)trajectoryStatus.value='Editor preview';previous=-1;clearEcho();draw();"
  ]
];
  for(const [before,after] of patches){
    if(page.split(before).length!==2)throw Error('Trajectory rehearsal adapter marker mismatch: '+before);
    page=page.replace(before,()=>after);
  }
  return page;
}
