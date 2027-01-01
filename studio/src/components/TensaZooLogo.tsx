import { useId } from "react";

interface TensaZooLogoProps {
  className?: string;
}

/**
 * Tensa-Zoo emblem: sibling to Tensa's anodized terracotta-copper Penrose tensor hexagon,
 * paired with an emerald edge-node beacon signifying local browser & edge-device models.
 */
export function TensaZooLogo({ className = "h-8 w-8" }: TensaZooLogoProps) {
  const uid = useId().replace(/:/g, "");
  const id = (name: string) => `tz-${uid}-${name}`;

  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 64 64"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={id("bg")} x1="8" y1="2" x2="56" y2="62" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2E2B27" />
          <stop offset="48%" stopColor="#191816" />
          <stop offset="100%" stopColor="#0E0D0C" />
        </linearGradient>
        <radialGradient id={id("aura")} cx="32" cy="32" r="22" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F09675" stopOpacity="0.4" />
          <stop offset="45%" stopColor="#D97757" stopOpacity="0.14" />
          <stop offset="100%" stopColor="#D97757" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={id("r0")} x1="20" y1="10" x2="52" y2="34" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F9BDA3" />
          <stop offset="50%" stopColor="#E38261" />
          <stop offset="100%" stopColor="#C86140" />
        </linearGradient>
        <linearGradient id={id("r1")} x1="48" y1="30" x2="18" y2="54" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FFFDF9" />
          <stop offset="55%" stopColor="#F1ECE1" />
          <stop offset="100%" stopColor="#D8D0C0" />
        </linearGradient>
        <linearGradient id={id("r2")} x1="12" y1="44" x2="32" y2="12" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#B08A6F" />
          <stop offset="52%" stopColor="#D7B49A" />
          <stop offset="100%" stopColor="#F1D9C5" />
        </linearGradient>
      </defs>
      <rect x="2" y="2" width="60" height="60" rx="15" fill={`url(#${id("bg")})`} />
      <rect x="2" y="2" width="60" height="60" rx="15" fill={`url(#${id("aura")})`} />
      <rect
        x="2.5"
        y="2.5"
        width="59"
        height="59"
        rx="14.5"
        stroke="#D97757"
        strokeOpacity="0.45"
        strokeWidth="1"
      />
      <path
        d="M 20.69 46.86 L 13.48 42.70 L 13.48 21.30 L 19.13 18.04 L 19.13 39.43 L 26.34 43.59 Z"
        fill={`url(#${id("r2")})`}
      />
      <path
        d="M 50.52 34.37 L 50.52 42.70 L 32.00 53.39 L 26.34 50.12 L 44.87 39.43 L 44.87 31.10 Z"
        fill={`url(#${id("r1")})`}
      />
      <path
        d="M 24.79 14.77 L 32.00 10.61 L 50.52 21.30 L 50.52 27.84 L 32.00 17.14 L 24.79 21.30 Z"
        fill={`url(#${id("r0")})`}
      />
      <path d="M 32.00 32.00 L 26.67 28.93 L 32.00 25.85 L 37.33 28.93 Z" fill="#F9BE9F" />
      <path d="M 32.00 32.00 L 26.67 28.93 L 26.67 35.08 L 32.00 38.15 Z" fill="#FFFDF9" />
      <path d="M 32.00 32.00 L 37.33 28.93 L 37.33 35.08 L 32.00 38.15 Z" fill="#D36B49" />
      <circle cx="48" cy="14" r="3.2" fill="#46D18D" />
    </svg>
  );
}
