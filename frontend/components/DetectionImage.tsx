/* eslint-disable @next/next/no-img-element -- images come from the local API, not from a build-time asset */
import { Detection } from "@/lib/api";

interface DetectionImageProps {
  src: string;
  alt: string;
  detection?: Detection | null;
}

/** An observation photo with the detector's boxes drawn over it (box coordinates are fractions of the image). */
export function DetectionImage({ src, alt, detection }: DetectionImageProps) {
  return (
    <div className="relative inline-block max-w-full">
      <img src={src} alt={alt} className="block max-h-[28rem] w-auto max-w-full rounded-2xl" />
      {detection?.boxes.map((box, index) => (
        <div
          key={index}
          className="pointer-events-none absolute border-2 border-emerald-400 shadow-[0_0_0_1px_rgba(0,0,0,0.55)]"
          style={{
            left: `${box.x0 * 100}%`,
            top: `${box.y0 * 100}%`,
            width: `${(box.x1 - box.x0) * 100}%`,
            height: `${(box.y1 - box.y0) * 100}%`,
          }}
        >
          <span className="absolute left-0 top-0 bg-black/75 px-1.5 py-0.5 text-[11px] font-semibold text-white">
            {Math.round(box.confidence * 100)}%
          </span>
        </div>
      ))}
    </div>
  );
}

/** Plain-language statement of what the detector found. */
export function DetectionNotice({ detection }: { detection?: Detection | null }) {
  if (!detection) {
    return (
      <p className="rounded-xl bg-paper px-4 py-3 text-sm leading-6 text-slate-600">
        Mosquito detector not run (not installed on this machine, or an older record). The genus model names a genus
        for any picture, even one without a mosquito.
      </p>
    );
  }
  if (detection.boxes.length === 0) {
    return (
      <p role="alert" className="rounded-xl bg-amber-50 px-4 py-3 text-sm font-medium leading-6 text-amber-900">
        No mosquito found by the detector. Treat the genus suggestion as unreliable, and try a closer, sharper photo
        or ask an expert.
      </p>
    );
  }
  return (
    <p className="rounded-xl bg-paper px-4 py-3 text-sm leading-6 text-slate-600">
      Detector found {detection.boxes.length} mosquito{detection.boxes.length === 1 ? "" : "es"} (green box
      {detection.boxes.length === 1 ? "" : "es"}). It was trained on single-mosquito photos, so extra specimens may be
      missed. The genus suggestion is computed on the whole picture.
    </p>
  );
}
