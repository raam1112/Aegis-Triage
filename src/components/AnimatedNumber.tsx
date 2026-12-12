import React, { useEffect, useState } from 'react';
import { useMotionValue, useSpring } from 'motion/react';

interface AnimatedNumberProps {
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  className?: string;
}

/** Smooth spring-tweened numeric readout with tabular numerals. */
export const AnimatedNumber: React.FC<AnimatedNumberProps> = ({
  value,
  decimals = 1,
  prefix = '',
  suffix = '',
  className = '',
}) => {
  const safeVal = Number.isFinite(value) ? value : 0;
  const mv = useMotionValue(safeVal);
  const spring = useSpring(mv, { stiffness: 120, damping: 20, mass: 0.8 });
  const [display, setDisplay] = useState<string>(safeVal.toFixed(decimals));

  useEffect(() => {
    mv.set(safeVal);
  }, [mv, safeVal]);

  useEffect(() => {
    const unsub = spring.on('change', (latest) => {
      setDisplay(latest.toFixed(decimals));
    });
    return () => unsub();
  }, [spring, decimals]);

  return (
    <span className={`font-mono tabular-nums ${className}`}>
      {prefix}
      {Number.isFinite(value) ? display : '—'}
      {suffix}
    </span>
  );
};
