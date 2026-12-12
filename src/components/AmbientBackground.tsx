import React, { useEffect, useRef } from 'react';
import { ThemeMode } from '../hooks/useTheme';

interface AmbientBackgroundProps {
  theme: ThemeMode;
}

/**
 * Lightweight animated gradient mesh + cursor-reactive subtle grid/particles.
 * Automatically pauses when the browser tab is hidden or when prefers-reduced-motion is enabled.
 */
export const AmbientBackground: React.FC<AmbientBackgroundProps> = ({ theme }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const particles = Array.from({ length: 42 }, (_, i) => ({
      x: ((i * 197.3) % 100) / 100 * width,
      y: ((i * 311.7) % 100) / 100 * height,
      vx: (((i * 17) % 11) - 5) * 0.045,
      vy: (((i * 29) % 11) - 5) * 0.045,
      r: 1.1 + (i % 3) * 0.55,
      hue: i % 2 === 0 ? 'cyan' : 'violet',
    }));

    const pointer = { x: width * 0.5, y: height * 0.35, active: false };

    const onPointerMove = (e: PointerEvent) => {
      pointer.x = e.clientX;
      pointer.y = e.clientY;
      pointer.active = true;
    };

    let rafId = 0;
    let isHidden = document.hidden;

    const drawFrame = () => {
      ctx.clearRect(0, 0, width, height);

      // Subtle architectural dot grid
      const spacing = 48;
      const gridAlpha = theme === 'dark' ? 0.09 : 0.08;
      ctx.fillStyle = theme === 'dark' ? `rgba(148,163,184,${gridAlpha})` : `rgba(15,23,42,${gridAlpha})`;
      for (let gx = (spacing / 2); gx < width; gx += spacing) {
        for (let gy = (spacing / 2); gy < height; gy += spacing) {
          ctx.fillRect(gx, gy, 1, 1);
        }
      }

      // Soft cursor-reactive glow
      if (pointer.active) {
        const grad = ctx.createRadialGradient(pointer.x, pointer.y, 0, pointer.x, pointer.y, 260);
        if (theme === 'dark') {
          grad.addColorStop(0, 'rgba(34, 211, 238, 0.08)');
          grad.addColorStop(0.5, 'rgba(139, 92, 246, 0.04)');
          grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        } else {
          grad.addColorStop(0, 'rgba(6, 182, 212, 0.08)');
          grad.addColorStop(0.5, 'rgba(139, 92, 246, 0.04)');
          grad.addColorStop(1, 'rgba(255, 255, 255, 0)');
        }
        ctx.fillStyle = grad;
        ctx.fillRect(0, 0, width, height);
      }

      // Subtle drifting particles
      for (const p of particles) {
        if (!reduceMotion) {
          p.x += p.vx;
          p.y += p.vy;
          if (pointer.active) {
            const dx = pointer.x - p.x;
            const dy = pointer.y - p.y;
            const distSq = dx * dx + dy * dy;
            if (distSq < 220 * 220 && distSq > 4) {
              p.x += dx * 0.0005;
              p.y += dy * 0.0005;
            }
          }
          if (p.x < -10) p.x = width + 10;
          if (p.x > width + 10) p.x = -10;
          if (p.y < -10) p.y = height + 10;
          if (p.y > height + 10) p.y = -10;
        }

        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle =
          p.hue === 'cyan'
            ? theme === 'dark'
              ? 'rgba(34, 211, 238, 0.34)'
              : 'rgba(8, 145, 178, 0.25)'
            : theme === 'dark'
              ? 'rgba(167, 139, 250, 0.30)'
              : 'rgba(124, 58, 237, 0.22)';
        ctx.fill();
      }
    };

    const loop = () => {
      if (isHidden) return;
      drawFrame();
      if (!reduceMotion) {
        rafId = window.requestAnimationFrame(loop);
      }
    };

    const onVisibilityChange = () => {
      isHidden = document.hidden;
      if (!isHidden && !reduceMotion) {
        rafId = window.requestAnimationFrame(loop);
      } else if (rafId) {
        window.cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    drawFrame();
    if (!reduceMotion && !isHidden) {
      rafId = window.requestAnimationFrame(loop);
    }

    window.addEventListener('resize', resize, { passive: true });
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    document.addEventListener('visibilitychange', onVisibilityChange);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', resize);
      window.removeEventListener('pointermove', onPointerMove);
      document.removeEventListener('visibilitychange', onVisibilityChange);
    };
  }, [theme]);

  return (
    <div className="fixed inset-0 -z-10 overflow-hidden pointer-events-none no-print" aria-hidden="true">
      {/* Subtle animated gradient mesh orbs */}
      <div
        className={`absolute -top-40 -left-32 w-[38rem] h-[38rem] rounded-full blur-[130px] transition-opacity duration-500 ${
          theme === 'dark' ? 'bg-cyan-500/12' : 'bg-cyan-400/15'
        }`}
      />
      <div
        className={`absolute top-1/3 -right-40 w-[34rem] h-[34rem] rounded-full blur-[130px] transition-opacity duration-500 ${
          theme === 'dark' ? 'bg-violet-600/12' : 'bg-violet-400/14'
        }`}
      />
      <div
        className={`absolute bottom-0 left-1/3 w-[32rem] h-[32rem] rounded-full blur-[140px] transition-opacity duration-500 ${
          theme === 'dark' ? 'bg-emerald-500/6' : 'bg-emerald-400/10'
        }`}
      />
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full" />
    </div>
  );
};
