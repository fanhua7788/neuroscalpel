import type { SVGProps } from "react";

type IconProps = SVGProps<SVGSVGElement>;

function StrokeIcon({ children, ...props }: IconProps) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      {children}
    </svg>
  );
}

export function IconPulse(props: IconProps) {
  return (
    <StrokeIcon {...props}>
      <path d="M2.5 12.5h3.1l2.1-6.2 3.7 12.2 2.6-8.4 1.6 2.4h5.9" />
    </StrokeIcon>
  );
}

export function IconCircuit(props: IconProps) {
  return (
    <StrokeIcon {...props}>
      <circle cx="6.2" cy="6.6" r="2.1" />
      <circle cx="17.8" cy="6.6" r="2.1" />
      <circle cx="12" cy="17.4" r="2.1" />
      <path d="M8.1 7.7 10.7 15.4M15.9 7.7 13.3 15.4M8.4 6.6h7.2" />
    </StrokeIcon>
  );
}

export function IconDial(props: IconProps) {
  return (
    <StrokeIcon {...props}>
      <circle cx="12" cy="12" r="8.4" />
      <path d="M12 6.6V12l3.6 2.1" />
      <path d="M12 2.6v1.5M12 19.9v1.5M2.6 12h1.5M19.9 12h1.5" />
    </StrokeIcon>
  );
}

export function IconBolt(props: IconProps) {
  return (
    <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true" focusable="false" {...props}>
      <path d="M13.4 2.2 5.1 13.3h5.1l-.9 8.5 8.7-11.6h-5.2l.6-8Z" />
    </svg>
  );
}

export function IconSliders(props: IconProps) {
  return (
    <StrokeIcon {...props}>
      <path d="M3.5 7h7.2M15.3 7h5.2M3.5 12h2.2M9.7 12h10.8M3.5 17h9.2M16.7 17h3.8" />
      <circle cx="13" cy="7" r="2.1" />
      <circle cx="7.6" cy="12" r="2.1" />
      <circle cx="14.6" cy="17" r="2.1" />
    </StrokeIcon>
  );
}

export function IconEye(props: IconProps) {
  return (
    <StrokeIcon {...props}>
      <path d="M2.6 12S6.1 5.9 12 5.9 21.4 12 21.4 12 17.9 18.1 12 18.1 2.6 12 2.6 12Z" />
      <circle cx="12" cy="12" r="2.7" />
    </StrokeIcon>
  );
}

export function IconDice(props: IconProps) {
  return (
    <StrokeIcon {...props}>
      <rect x="4" y="4" width="16" height="16" rx="3.2" />
      <circle cx="8.6" cy="8.6" r="1.05" fill="currentColor" stroke="none" />
      <circle cx="15.4" cy="8.6" r="1.05" fill="currentColor" stroke="none" />
      <circle cx="12" cy="12" r="1.05" fill="currentColor" stroke="none" />
      <circle cx="8.6" cy="15.4" r="1.05" fill="currentColor" stroke="none" />
      <circle cx="15.4" cy="15.4" r="1.05" fill="currentColor" stroke="none" />
    </StrokeIcon>
  );
}
