"use client";

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Fields, quantity } from "./RunDetailShared";

type Location = { x: number; y: number; thickness: number };

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function readMap(points: unknown[]) {
  const values: number[] = [];
  const locations: Location[] = [];
  for (const entry of points) {
    if (!entry || typeof entry !== "object") continue;
    const {
      thickness_nm: thickness,
      x_mm: x,
      y_mm: y,
      r_mm: radius,
      theta_deg: angle,
    } = entry as Record<string, unknown>;
    if (!finite(thickness)) continue;
    values.push(thickness);
    if (finite(x) && finite(y)) {
      locations.push({ x, y, thickness });
    } else if (finite(radius) && radius >= 0 && finite(angle)) {
      const radians = ((angle % 360) * Math.PI) / 180;
      locations.push({
        x: radius * Math.cos(radians),
        y: radius * Math.sin(radians),
        thickness,
      });
    }
  }
  return { values: values.sort((a, b) => a - b), locations };
}

function distribution(values: number[]) {
  const low = values[0];
  const high = values[values.length - 1];
  const count =
    low === high ? 1 : Math.min(10, Math.ceil(Math.sqrt(values.length)));
  const bins = Array.from({ length: count }, (_, i) => ({
    start: low + (high - low) * (i / count),
    end: i === count - 1 ? high : low + (high - low) * ((i + 1) / count),
    count: 0,
  }));
  // Compare the sorted readings against the same bounds displayed in the table.
  let index = 0;
  for (const value of values) {
    while (index < count - 1 && value >= bins[index].end) index++;
    bins[index].count++;
  }
  return bins;
}

const compact = (value: number) => String(Number(value.toPrecision(7)));
const ink = (ratio: number) => "hsl(" + (220 - 185 * ratio) + " 78% 40%)";
function Scatter({
  locations,
  low,
  high,
}: {
  locations: Location[];
  low: number;
  high: number;
}) {
  const extent = locations.reduce(
    (v, p) => Math.max(v, Math.abs(p.x), Math.abs(p.y)),
    0,
  );
  const visible = locations.slice(0, 2000);
  const offset = (coord: number) => (extent ? (coord / extent) * 138 : 0);
  return (
    <figure className="min-w-0">
      <svg
        className="mx-auto max-w-sm w-full"
        viewBox="0 0 340 340"
        role="img"
        aria-label="Thickness by horizontal and vertical position in millimetres"
      >
        <rect x="32" y="32" width="276" height="276" fill="#f8fafc" />
        <path d="M32,170H308 M170,32V308" stroke="#94a3b8" strokeWidth="1" />
        <g fill="currentColor" fontSize="11" textAnchor="middle">
          <text x="170" y="19">
            +Y
          </text>
          <text x="170" y="326">
            −Y
          </text>
          <text x="16" y="174">
            −X
          </text>
          <text x="324" y="174">
            +X
          </text>
        </g>
        {visible.map(({ x, y, thickness }, i) => (
          <circle
            key={i}
            cx={170 + offset(x)}
            cy={170 - offset(y)}
            fill={ink(high === low ? 0 : (thickness - low) / (high - low))}
            r={visible.length > 250 ? 3 : 5}
            stroke="white"
            strokeWidth=".7"
          >
            <title>
              {"x " +
                compact(x) +
                " mm · y " +
                compact(y) +
                " mm · " +
                thickness +
                " nm"}
            </title>
          </circle>
        ))}
      </svg>
      <figcaption className="space-y-2 text-sm">
        <div className="flex justify-center gap-2 items-center tabular-nums">
          <span
            style={{ backgroundColor: ink(0) }}
            className="inline-block size-3 rounded-full"
          />
          {low} nm
          {high !== low && (
            <>
              to{" "}
              <span
                style={{ backgroundColor: ink(1) }}
                className="inline-block size-3 rounded-full"
              />
              {high} nm
            </>
          )}
        </div>
        <p className="text-muted-foreground">
          {extent
            ? "Both axes span ±" + compact(extent) + " mm."
            : "All located samples are at the origin."}{" "}
          Radial angles increase counterclockwise from +X. Overlapping points
          may obscure each other.
          {locations.length > visible.length &&
            " Showing the first " +
              visible.length +
              " located points. Export the result to inspect every sample."}
        </p>
      </figcaption>
    </figure>
  );
}

export function RunDetailMap({ points }: { points: unknown }) {
  const samples = Array.isArray(points) ? points : [];
  const { values, locations } = readMap(samples);
  if (!values.length)
    return (
      <p className="text-sm text-muted-foreground">
        {samples.length
          ? "The map contains no numeric thickness readings in nanometres."
          : "No individual thickness readings were recorded."}
      </p>
    );
  const low = values[0],
    high = values[values.length - 1];
  const middle = Math.floor(values.length / 2);
  const median =
    values.length % 2
      ? values[middle]
      : values[middle - 1] / 2 + values[middle] / 2;
  const bins = distribution(values);
  return (
    <Card>
      <CardHeader>
        <CardTitle>Thickness readings</CardTitle>
        <CardDescription>
          The distribution uses {values.length} of {samples.length} map entries
          with numeric thickness. {locations.length} have coordinates in
          millimetres. The plot shows only recorded locations.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <Fields
          items={[
            ["Valid readings", values.length],
            ["Minimum", quantity(low, " nm")],
            ["Median", compact(median) + " nm"],
            ["Maximum", quantity(high, " nm")],
          ]}
        />
        <div className="grid gap-5 items-start md:grid-cols-2">
          {!!locations.length && (
            <Scatter locations={locations} low={low} high={high} />
          )}
          <div className="pt-4">
            <h3 className="font-medium">Thickness distribution</h3>
            <table className="w-full text-left text-sm tabular-nums mt-3">
              <thead>
                <tr>
                  <th className="py-2">Thickness (nm)</th>
                  <th className="py-2">Readings</th>
                </tr>
              </thead>
              <tbody>
                {bins.map((bin, i) => (
                  <tr key={i} className="border-t">
                    <td className="py-2 pr-2 [overflow-wrap:anywhere]">
                      {bin.start === bin.end
                        ? bin.start
                        : "[" +
                          compact(bin.start) +
                          ", " +
                          compact(bin.end) +
                          (i === bins.length - 1 ? "]" : ")")}
                    </td>
                    <td className="w-2/5">
                      <div className="flex items-center gap-2">
                        <span className="min-w-6">{bin.count}</span>
                        <div className="grow bg-slate-100 rounded">
                          <div
                            className="h-2 rounded bg-blue-600"
                            style={{
                              width: (100 * bin.count) / values.length + "%",
                            }}
                          />
                        </div>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {bins.length > 1 && (
              <p className="mt-3 text-sm text-muted-foreground">
                Each interval includes its lower bound. Only the final interval
                includes its upper bound. Labels are rounded.
              </p>
            )}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
