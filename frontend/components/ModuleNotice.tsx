import Link from "next/link";

interface ModuleNoticeProps {
  phase: string;
  title: string;
  description: string;
  requirement: string;
}

export function ModuleNotice({
  phase,
  title,
  description,
  requirement,
}: ModuleNoticeProps) {
  return (
    <section className="mx-auto max-w-4xl px-5 py-16">
      <p className="text-xs font-bold uppercase tracking-[0.2em] text-forest">
        {phase}
      </p>
      <h1 className="mt-3 text-4xl font-semibold tracking-tight text-ink">
        {title}
      </h1>
      <p className="mt-5 max-w-2xl text-lg leading-8 text-slate-600">
        {description}
      </p>
      <div className="mt-8 rounded-3xl border border-line bg-white p-6 shadow-card">
        <p className="font-semibold text-ink">No validated results to show yet</p>
        <p className="mt-2 leading-7 text-slate-600">{requirement}</p>
        <p className="mt-4 rounded-2xl bg-leaf/60 px-4 py-3 text-sm leading-6 text-forest">
          This page will show measured project outputs when they exist. It does
          not generate demo predictions or imply that an audit, training run,
          or expert review has happened.
        </p>
      </div>
      <Link
        href="/"
        className="mt-7 inline-flex rounded-full bg-forest px-5 py-3 text-sm font-semibold text-white hover:bg-ink"
      >
        Return to overview
      </Link>
    </section>
  );
}
