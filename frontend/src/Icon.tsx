import {
  Activity, AlertTriangle, Box, CircleDot, Cpu, Database, FlaskConical, Gauge,
  LineChart, LogOut, Menu, RefreshCw, SlidersHorizontal, X, type LucideIcon,
} from "lucide-react";

const ICONS: Record<string, LucideIcon> = {
  overview: Gauge,
  live: Activity,
  diagnostics: Cpu,
  testing: FlaskConical,
  collection: CircleDot,
  datasets: Database,
  training: LineChart,
  registry: Box,
  alarm: AlertTriangle,
  settings: SlidersHorizontal,
  logout: LogOut,
  refresh: RefreshCw,
  close: X,
  menu: Menu,
};

export function Icon({ name, size = 18 }: { name: string; size?: number }) {
  const Cmp = ICONS[name];
  if (!Cmp) return null;
  return <Cmp size={size} strokeWidth={1.75} aria-hidden="true" focusable="false" />;
}
