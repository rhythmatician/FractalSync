// Shared read-only rehearsal palette automation.
export const smoothHuman=value=>{const x=Math.max(0,Math.min(1,value));return x*x*x*x*(35+x*(-84+x*(70-20*x)));};
export const humanPaletteAt=t=>smoothHuman((t-395.5)/3.5)*(1-smoothHuman((t-400.95)/1.05));
export const paletteCycleAt=t=>32*(1+8*humanPaletteAt(t));
export const paletteWavelengthAt=t=>Math.sqrt(paletteCycleAt(t)/32);
