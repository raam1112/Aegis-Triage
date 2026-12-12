import { useEffect, useState } from 'react';

export function useScrollSpy(sectionIds: readonly string[]) {
  const [activeId, setActiveId] = useState<string>(sectionIds[0] ?? 'hero');
  const [progress, setProgress] = useState<number>(0);

  useEffect(() => {
    let rafId = 0;

    const handleScroll = () => {
      if (rafId) return;
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        const scrollTop = window.scrollY;
        const maxScroll = Math.max(
          1,
          document.documentElement.scrollHeight - window.innerHeight,
        );
        setProgress(Math.max(0, Math.min(1, scrollTop / maxScroll)));

        const threshold = scrollTop + window.innerHeight * 0.34;
        let current = sectionIds[0] ?? 'hero';
        for (const id of sectionIds) {
          const el = document.getElementById(id);
          if (el && el.offsetTop <= threshold) {
            current = id;
          }
        }
        setActiveId(current);
      });
    };

    handleScroll();
    window.addEventListener('scroll', handleScroll, { passive: true });
    window.addEventListener('resize', handleScroll, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('scroll', handleScroll);
      window.removeEventListener('resize', handleScroll);
    };
  }, [sectionIds]);

  return { activeId, progress };
}
