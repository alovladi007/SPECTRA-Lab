'use client'

import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Switch } from '@/components/ui/switch';
import { Checkbox } from '@/components/ui/checkbox';
import { Separator } from '@/components/ui/separator';
import { 
  LineChart, Line, ScatterChart, Scatter, AreaChart, Area, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, 
  ResponsiveContainer, ReferenceLine, ReferenceArea, Brush,
  ComposedChart, ErrorBar, Histogram, RadialBarChart, RadialBar,
  Heatmap, Contour
} from 'recharts';
import {
  Activity, AlertCircle, Download, FileText, Play, Save, Settings,
  Upload, Zap, Eye, Layers, TrendingUp, Thermometer, Gauge,
  Atom, Maximize, Target, Info, CheckCircle, Beaker,
  ScanLine, Lightbulb, Microscope, Grid3x3, Hexagon,
  BarChart3, Ruler, ArrowUpRight, ArrowDownRight, Database,
  Cpu, Camera, Aperture, Move, ZoomIn, ZoomOut, Crosshair,
  Scissors, Circle, Square, Triangle, PenTool, Eraser
} from 'lucide-react';
import * as THREE from 'three';
import { Canvas, useFrame, useLoader } from '@react-three/fiber';
import { OrbitControls, Grid, PerspectiveCamera } from '@react-three/drei';
import { DemoBanner } from '@/components/DemoBanner';

// Type definitions
interface MicroscopyImage {
  id: string;
  type: 'SEM' | 'TEM' | 'AFM' | 'Optical';
  mode: string;
  data: number[][];
  metadata: {
    pixelSize: number;
    magnification?: number;
    voltage?: number;
    workingDistance?: number;
    scanSize?: [number, number];
  };
  timestamp: Date;
}

interface Particle {
  id: number;
  centroid: [number, number];
  area: number;
  perimeter: number;
  diameter: number;
  circularity: number;
  aspectRatio: number;
  orientation: number;
  intensityMean: number;
}

interface AFMData {
  height: number[][];
  amplitude?: number[][];
  phase?: number[][];
  forceCurves?: number[][];
  roughness?: {
    Sa: number;
    Sq: number;
    Sp: number;
    Sv: number;
    Ssk: number;
    Sku: number;
  };
}

interface MeasurementResult {
  type: string;
  value: number;
  unit: string;
  error?: number;
  confidence?: number;
}

// Image Viewer Component
const ImageViewer: React.FC<{
  image: number[][];
  colormap?: string;
  onRegionSelect?: (region: [number, number, number, number]) => void;
}> = ({ image, colormap = 'grayscale', onRegionSelect }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [selecting, setSelecting] = useState(false);
  const [selection, setSelection] = useState<[number, number, number, number] | null>(null);
  
  useEffect(() => {
    if (!canvasRef.current || !image) return;
    
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    // Draw image
    const imageData = ctx.createImageData(image[0].length, image.length);
    
    for (let y = 0; y < image.length; y++) {
      for (let x = 0; x < image[0].length; x++) {
        const idx = (y * image[0].length + x) * 4;
        const value = image[y][x] * 255;
        
        if (colormap === 'grayscale') {
          imageData.data[idx] = value;
          imageData.data[idx + 1] = value;
          imageData.data[idx + 2] = value;
        } else if (colormap === 'viridis') {
          // Simplified viridis colormap
          imageData.data[idx] = value * 0.3;
          imageData.data[idx + 1] = value * 0.7;
          imageData.data[idx + 2] = value * 0.5;
        }
        imageData.data[idx + 3] = 255;
      }
    }
    
    ctx.putImageData(imageData, 0, 0);
    
    // Apply zoom and pan
    ctx.save();
    ctx.scale(zoom, zoom);
    ctx.translate(pan.x, pan.y);
    ctx.restore();
    
    // Draw selection
    if (selection) {
      ctx.strokeStyle = 'yellow';
      ctx.lineWidth = 2;
      ctx.strokeRect(...selection);
    }
  }, [image, colormap, zoom, pan, selection]);
  
  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 0.9 : 1.1;
    setZoom(prev => Math.max(0.1, Math.min(10, prev * delta)));
  };
  
  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.shiftKey) {
      setSelecting(true);
      const rect = canvasRef.current?.getBoundingClientRect();
      if (rect) {
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        setSelection([x, y, 0, 0]);
      }
    }
  };
  
  const handleMouseMove = (e: React.MouseEvent) => {
    if (selecting && selection) {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (rect) {
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        setSelection([selection[0], selection[1], x - selection[0], y - selection[1]]);
      }
    }
  };
  
  const handleMouseUp = () => {
    if (selecting && selection && onRegionSelect) {
      onRegionSelect(selection);
    }
    setSelecting(false);
  };
  
  return (
    <div className="relative">
      <canvas
        ref={canvasRef}
        width={image?.[0]?.length || 512}
        height={image?.length || 512}
        className="border rounded cursor-crosshair"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
      />
      <div className="absolute top-2 right-2 flex gap-2">
        <Button size="sm" variant="secondary" onClick={() => setZoom(zoom * 1.2)}>
          <ZoomIn className="w-4 h-4" />
        </Button>
        <Button size="sm" variant="secondary" onClick={() => setZoom(zoom * 0.8)}>
          <ZoomOut className="w-4 h-4" />
        </Button>
        <Button size="sm" variant="secondary" onClick={() => setZoom(1)}>
          1:1
        </Button>
      </div>
      <div className="absolute bottom-2 left-2">
        <Badge>{Math.round(zoom * 100)}%</Badge>
      </div>
    </div>
  );
};

// 3D Surface Mesh Component (must be inside Canvas)
const Surface3DMesh: React.FC<{ heightMap: number[][], scanSize: [number, number] }> = ({ heightMap, scanSize }) => {
  const meshRef = useRef<THREE.Mesh>(null);

  useFrame(() => {
    if (meshRef.current) {
      meshRef.current.rotation.z += 0.001;
    }
  });

  const geometry = useMemo(() => {
    const geo = new THREE.PlaneGeometry(
      scanSize[0] / 100,
      scanSize[1] / 100,
      heightMap[0].length - 1,
      heightMap.length - 1
    );

    const vertices = geo.attributes.position.array as Float32Array;
    for (let y = 0; y < heightMap.length; y++) {
      for (let x = 0; x < heightMap[0].length; x++) {
        const idx = (y * heightMap[0].length + x) * 3;
        vertices[idx + 2] = heightMap[y][x] / 100;
      }
    }

    geo.computeVertexNormals();
    return geo;
  }, [heightMap, scanSize]);

  return (
    <mesh ref={meshRef} geometry={geometry}>
      <meshStandardMaterial
        color="#8884d8"
        roughness={0.4}
        metalness={0.3}
        wireframe={false}
      />
    </mesh>
  );
};

// 3D Surface Viewer for AFM
const Surface3DViewer: React.FC<{ heightMap: number[][], scanSize: [number, number] }> = ({ heightMap, scanSize }) => {
  return (
    <Canvas camera={{ position: [0, -5, 5], fov: 50 }}>
      <ambientLight intensity={0.5} />
      <pointLight position={[10, 10, 10]} />
      <Surface3DMesh heightMap={heightMap} scanSize={scanSize} />
      <OrbitControls enableDamping />
      <Grid args={[10, 10]} />
    </Canvas>
  );
};

// Main Microscopy Interface Component
const MicroscopyInterface: React.FC = () => {
  // State management
  const [selectedTechnique, setSelectedTechnique] = useState<'SEM' | 'TEM' | 'AFM' | 'Optical'>('SEM');
  const [currentImage, setCurrentImage] = useState<MicroscopyImage | null>(null);
  const [isAcquiring, setIsAcquiring] = useState(false);
  const [analysisResults, setAnalysisResults] = useState<any>(null);
  
  // SEM parameters
  const [semParams, setSemParams] = useState({
    voltage: 15,
    current: 1,
    workingDistance: 10,
    magnification: 10000,
    detector: 'SE',
    scanSpeed: 'normal'
  });
  
  // TEM parameters
  const [temParams, setTemParams] = useState({
    voltage: 200,
    mode: 'BF',
    magnification: 50000,
    defocus: 0,
    objectiveAperture: 40
  });
  
  // AFM parameters
  const [afmParams, setAfmParams] = useState({
    mode: 'tapping',
    scanSize: [1000, 1000],
    scanRate: 1,
    setPoint: 0.5,
    gain: [1, 1],
    resolution: 256
  });

  // Optical parameters
  const [opticalParams, setOpticalParams] = useState({
    magnification: 100,
    illumination: 'brightfield',
    aperture: 0.95,
    filter: 'none',
    exposureTime: 100
  });

  // Measurement tools state
  const [selectedTool, setSelectedTool] = useState<string | null>(null);
  const [measurements, setMeasurements] = useState<Array<{
    id: number;
    type: string;
    value: number;
    unit: string;
    timestamp: Date;
  }>>([]);

  // Load demo data
  const loadDemoData = useCallback(() => {
    // Generate synthetic image based on technique
    const size = 512;
    const imageData = Array.from({ length: size }, () => 
      Array.from({ length: size }, () => Math.random())
    );
    
    setCurrentImage({
      id: 'demo_' + Date.now(),
      type: selectedTechnique,
      mode: selectedTechnique === 'SEM' ? 'SE' : selectedTechnique === 'TEM' ? 'BF' : 'height',
      data: imageData,
      metadata: {
        pixelSize: selectedTechnique === 'TEM' ? 0.1 : selectedTechnique === 'AFM' ? 4 : 5,
        magnification: selectedTechnique === 'SEM' ? 10000 : selectedTechnique === 'TEM' ? 50000 : undefined,
        voltage: selectedTechnique === 'AFM' ? undefined : selectedTechnique === 'SEM' ? 15 : 200,
        scanSize: selectedTechnique === 'AFM' ? [1000, 1000] : undefined
      },
      timestamp: new Date()
    });
    
    // Generate demo analysis results
    setAnalysisResults({
      particles: Array.from({ length: 20 }, (_, i) => ({
        id: i,
        diameter: 20 + Math.random() * 30,
        circularity: 0.7 + Math.random() * 0.3,
        area: Math.random() * 1000
      })),
      roughness: {
        Sa: 2.5 + Math.random(),
        Sq: 3.2 + Math.random(),
        Sp: 8.5 + Math.random(),
        Sv: 7.2 + Math.random()
      }
    });
  }, [selectedTechnique]);

  // Start acquisition
  const startAcquisition = useCallback(async () => {
    setIsAcquiring(true);

    // Simulate acquisition
    await new Promise(resolve => setTimeout(resolve, 3000));

    loadDemoData();
    setIsAcquiring(false);
  }, [loadDemoData]);

  // Handle measurement tool selection
  const handleToolSelect = useCallback((tool: string) => {
    if (selectedTool === tool) {
      // Deselect if clicking the same tool
      setSelectedTool(null);
    } else {
      setSelectedTool(tool);
      // Simulate taking a measurement
      if (currentImage) {
        const newMeasurement = {
          id: Date.now(),
          type: tool,
          value: 0,
          unit: '',
          timestamp: new Date()
        };

        // Generate realistic values based on measurement type
        switch (tool) {
          case 'Distance':
            newMeasurement.value = 50 + Math.random() * 200;
            newMeasurement.unit = 'nm';
            break;
          case 'Area':
            newMeasurement.value = 1000 + Math.random() * 5000;
            newMeasurement.unit = 'nm²';
            break;
          case 'Rectangle ROI':
            newMeasurement.value = 100 + Math.random() * 50;
            newMeasurement.unit = 'nm';
            break;
          case 'Profile Line':
            newMeasurement.value = 5 + Math.random() * 10;
            newMeasurement.unit = 'nm';
            break;
          case 'Point Analysis':
            newMeasurement.value = 150 + Math.random() * 100;
            newMeasurement.unit = 'counts';
            break;
        }

        setMeasurements(prev => [newMeasurement, ...prev].slice(0, 10)); // Keep last 10 measurements
      }
    }
  }, [selectedTool, currentImage]);

  // Clear all measurements
  const clearMeasurements = useCallback(() => {
    setMeasurements([]);
    setSelectedTool(null);
  }, []);

  // Particle size distribution chart data
  const particleSizeData = useMemo(() => {
    if (!analysisResults?.particles) return [];
    
    const bins = Array.from({ length: 10 }, (_, i) => ({
      range: `${20 + i * 5}-${25 + i * 5}`,
      count: 0
    }));
    
    analysisResults.particles.forEach((p: any) => {
      const binIdx = Math.floor((p.diameter - 20) / 5);
      if (binIdx >= 0 && binIdx < 10) {
        bins[binIdx].count++;
      }
    });
    
    return bins;
  }, [analysisResults]);

  // Roughness parameters for chart
  const roughnessData = useMemo(() => {
    if (!analysisResults?.roughness) return [];
    
    return Object.entries(analysisResults.roughness).map(([key, value]) => ({
      parameter: key,
      value: value as number
    }));
  }, [analysisResults]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <div>
              <CardTitle className="flex items-center gap-2">
                <Microscope className="w-6 h-6" />
                Microscopy Analysis Suite
              </CardTitle>
              <CardDescription>
                SEM, TEM, AFM, and Optical Microscopy - Unified Interface
              </CardDescription>
            </div>
            <div className="flex gap-2">
              <Badge variant={currentImage ? 'success' : 'secondary'}>
                {currentImage ? `${currentImage.type} Image` : 'No Image'}
              </Badge>
              {isAcquiring && <Badge variant="warning">Acquiring...</Badge>}
            </div>
          </div>
        </CardHeader>
      </Card>

      {/* Technique Selection */}
      <Card>
        <CardContent className="pt-6">
          <div className="grid grid-cols-4 gap-4">
            <Button
              variant={selectedTechnique === 'SEM' ? 'default' : 'outline'}
              onClick={() => setSelectedTechnique('SEM')}
              className="h-auto py-4 flex-col gap-2"
            >
              <Camera className="w-6 h-6" />
              <div>
                <div className="font-bold">SEM</div>
                <div className="text-xs opacity-70">Scanning Electron</div>
              </div>
            </Button>
            <Button
              variant={selectedTechnique === 'TEM' ? 'default' : 'outline'}
              onClick={() => setSelectedTechnique('TEM')}
              className="h-auto py-4 flex-col gap-2"
            >
              <Aperture className="w-6 h-6" />
              <div>
                <div className="font-bold">TEM</div>
                <div className="text-xs opacity-70">Transmission Electron</div>
              </div>
            </Button>
            <Button
              variant={selectedTechnique === 'AFM' ? 'default' : 'outline'}
              onClick={() => setSelectedTechnique('AFM')}
              className="h-auto py-4 flex-col gap-2"
            >
              <Grid3x3 className="w-6 h-6" />
              <div>
                <div className="font-bold">AFM</div>
                <div className="text-xs opacity-70">Atomic Force</div>
              </div>
            </Button>
            <Button
              variant={selectedTechnique === 'Optical' ? 'default' : 'outline'}
              onClick={() => setSelectedTechnique('Optical')}
              className="h-auto py-4 flex-col gap-2"
            >
              <Lightbulb className="w-6 h-6" />
              <div>
                <div className="font-bold">Optical</div>
                <div className="text-xs opacity-70">Light Microscopy</div>
              </div>
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* Acquisition Section */}
      <div className="grid grid-cols-2 gap-4">
        {/* Parameters Panel */}
        <Card>
              <CardHeader>
                <CardTitle className="text-lg">
                  {selectedTechnique} Parameters
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {selectedTechnique === 'SEM' && (
                  <>
                    <div className="space-y-2">
                      <Label>Accelerating Voltage (kV)</Label>
                      <input
                        type="range"
                        value={semParams.voltage}
                        onChange={(e) => setSemParams({ ...semParams, voltage: parseFloat(e.target.value) })}
                        min={1}
                        max={30}
                        step={0.5}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{semParams.voltage} kV</span>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Beam Current (nA)</Label>
                      <input
                        type="range"
                        value={semParams.current}
                        onChange={(e) => setSemParams({ ...semParams, current: parseFloat(e.target.value) })}
                        min={0.1}
                        max={10}
                        step={0.1}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{semParams.current} nA</span>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Working Distance (mm)</Label>
                      <input
                        type="range"
                        value={semParams.workingDistance}
                        onChange={(e) => setSemParams({ ...semParams, workingDistance: parseFloat(e.target.value) })}
                        min={3}
                        max={25}
                        step={0.5}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{semParams.workingDistance} mm</span>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Detector</Label>
                      <Select
                        value={semParams.detector}
                        onValueChange={(v) => setSemParams({ ...semParams, detector: v })}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="SE">Secondary Electron</SelectItem>
                          <SelectItem value="BSE">Backscattered Electron</SelectItem>
                          <SelectItem value="InLens">In-Lens</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </>
                )}

                {selectedTechnique === 'TEM' && (
                  <>
                    <div className="space-y-2">
                      <Label>Accelerating Voltage (kV)</Label>
                      <Select
                        value={temParams.voltage.toString()}
                        onValueChange={(v) => setTemParams({ ...temParams, voltage: parseInt(v) })}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="80">80 kV</SelectItem>
                          <SelectItem value="120">120 kV</SelectItem>
                          <SelectItem value="200">200 kV</SelectItem>
                          <SelectItem value="300">300 kV</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Imaging Mode</Label>
                      <Select
                        value={temParams.mode}
                        onValueChange={(v) => setTemParams({ ...temParams, mode: v })}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="BF">Bright Field</SelectItem>
                          <SelectItem value="DF">Dark Field</SelectItem>
                          <SelectItem value="HRTEM">High Resolution</SelectItem>
                          <SelectItem value="SAED">Diffraction</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Objective Aperture (μm)</Label>
                      <input
                        type="range"
                        value={temParams.objectiveAperture}
                        onChange={(e) => setTemParams({ ...temParams, objectiveAperture: parseFloat(e.target.value) })}
                        min={10}
                        max={100}
                        step={10}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{temParams.objectiveAperture} μm</span>
                    </div>
                  </>
                )}

                {selectedTechnique === 'AFM' && (
                  <>
                    <div className="space-y-2">
                      <Label>Scanning Mode</Label>
                      <Select
                        value={afmParams.mode}
                        onValueChange={(v) => setAfmParams({ ...afmParams, mode: v })}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="contact">Contact</SelectItem>
                          <SelectItem value="tapping">Tapping</SelectItem>
                          <SelectItem value="non-contact">Non-Contact</SelectItem>
                          <SelectItem value="phase">Phase Imaging</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Scan Size (nm)</Label>
                      <div className="grid grid-cols-2 gap-2">
                        <Input
                          type="number"
                          value={afmParams.scanSize[0]}
                          onChange={(e) => setAfmParams({
                            ...afmParams,
                            scanSize: [parseInt(e.target.value), afmParams.scanSize[1]]
                          })}
                        />
                        <Input
                          type="number"
                          value={afmParams.scanSize[1]}
                          onChange={(e) => setAfmParams({
                            ...afmParams,
                            scanSize: [afmParams.scanSize[0], parseInt(e.target.value)]
                          })}
                        />
                      </div>
                    </div>
                    
                    <div className="space-y-2">
                      <Label>Scan Rate (Hz)</Label>
                      <input
                        type="range"
                        value={afmParams.scanRate}
                        onChange={(e) => setAfmParams({ ...afmParams, scanRate: parseFloat(e.target.value) })}
                        min={0.1}
                        max={2}
                        step={0.1}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{afmParams.scanRate} Hz</span>
                    </div>
                  </>
                )}

                {selectedTechnique === 'Optical' && (
                  <>
                    <div className="space-y-2">
                      <Label>Magnification</Label>
                      <Select
                        value={opticalParams.magnification.toString()}
                        onValueChange={(v) => setOpticalParams({ ...opticalParams, magnification: parseInt(v) })}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="10">10×</SelectItem>
                          <SelectItem value="20">20×</SelectItem>
                          <SelectItem value="40">40×</SelectItem>
                          <SelectItem value="100">100×</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div className="space-y-2">
                      <Label>Illumination Mode</Label>
                      <Select
                        value={opticalParams.illumination}
                        onValueChange={(v) => setOpticalParams({ ...opticalParams, illumination: v })}
                      >
                        <SelectTrigger>
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="brightfield">Brightfield</SelectItem>
                          <SelectItem value="darkfield">Darkfield</SelectItem>
                          <SelectItem value="phase">Phase Contrast</SelectItem>
                          <SelectItem value="dic">DIC</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div className="space-y-2">
                      <Label>Numerical Aperture</Label>
                      <input
                        type="range"
                        value={opticalParams.aperture}
                        onChange={(e) => setOpticalParams({ ...opticalParams, aperture: parseFloat(e.target.value) })}
                        min={0.1}
                        max={1.4}
                        step={0.05}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{opticalParams.aperture.toFixed(2)}</span>
                    </div>

                    <div className="space-y-2">
                      <Label>Exposure Time (ms)</Label>
                      <input
                        type="range"
                        value={opticalParams.exposureTime}
                        onChange={(e) => setOpticalParams({ ...opticalParams, exposureTime: parseFloat(e.target.value) })}
                        min={10}
                        max={1000}
                        step={10}
                        className="w-full"
                      />
                      <span className="text-sm text-muted-foreground">{opticalParams.exposureTime} ms</span>
                    </div>
                  </>
                )}

                <Button
                  onClick={startAcquisition}
                  disabled={isAcquiring}
                  className="w-full"
                >
                  {isAcquiring ? (
                    <>
                      <Activity className="w-4 h-4 mr-2 animate-spin" />
                      Acquiring...
                    </>
                  ) : (
                    <>
                      <Play className="w-4 h-4 mr-2" />
                      Start Acquisition
                    </>
                  )}
                </Button>
              </CardContent>
            </Card>

            {/* Preview/Status Panel */}
            <Card>
              <CardHeader>
                <CardTitle className="text-lg">Live Preview</CardTitle>
              </CardHeader>
              <CardContent>
                {currentImage ? (
                  <ImageViewer image={currentImage.data} />
                ) : (
                  <div className="h-[400px] bg-muted rounded flex items-center justify-center">
                    <div className="text-center text-muted-foreground">
                      <Microscope className="w-16 h-16 mx-auto mb-4 opacity-20" />
                      <p>No image acquired</p>
                      <Button
                        variant="outline"
                        onClick={loadDemoData}
                        className="mt-4"
                      >
                        Load Demo Data
                      </Button>
                    </div>
                  </div>
                )}
                
                {currentImage && (
                  <div className="grid grid-cols-2 gap-4 mt-4">
                    <Card>
                      <CardContent className="pt-4">
                        <div className="text-sm text-muted-foreground">Field of View</div>
                        <div className="text-lg font-bold">
                          {currentImage.metadata.scanSize ? 
                            `${currentImage.metadata.scanSize[0]} × ${currentImage.metadata.scanSize[1]} nm` :
                            `${(currentImage.data[0].length * currentImage.metadata.pixelSize).toFixed(0)} × ${(currentImage.data.length * currentImage.metadata.pixelSize).toFixed(0)} nm`
                          }
                        </div>
                      </CardContent>
                    </Card>
                    <Card>
                      <CardContent className="pt-4">
                        <div className="text-sm text-muted-foreground">Pixel Size</div>
                        <div className="text-lg font-bold">
                          {currentImage.metadata.pixelSize.toFixed(2)} nm/px
                        </div>
                      </CardContent>
                    </Card>
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

      {/* Analysis Section */}
      <div className="space-y-4">
            {selectedTechnique === 'SEM' && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-lg">Particle Analysis</CardTitle>
                </CardHeader>
                <CardContent>
                  {analysisResults?.particles ? (
                    <>
                      <div className="grid grid-cols-3 gap-4 mb-4">
                        <Card>
                          <CardContent className="pt-4">
                            <div className="text-2xl font-bold">
                              {analysisResults.particles.length}
                            </div>
                            <p className="text-xs text-muted-foreground">Particles Detected</p>
                          </CardContent>
                        </Card>
                        <Card>
                          <CardContent className="pt-4">
                            <div className="text-2xl font-bold">
                              {(analysisResults.particles.reduce((sum: number, p: any) => sum + p.diameter, 0) / analysisResults.particles.length).toFixed(1)}
                            </div>
                            <p className="text-xs text-muted-foreground">Mean Diameter (nm)</p>
                          </CardContent>
                        </Card>
                        <Card>
                          <CardContent className="pt-4">
                            <div className="text-2xl font-bold">
                              {(analysisResults.particles.reduce((sum: number, p: any) => sum + p.circularity, 0) / analysisResults.particles.length).toFixed(2)}
                            </div>
                            <p className="text-xs text-muted-foreground">Mean Circularity</p>
                          </CardContent>
                        </Card>
                      </div>
                      
                      <ResponsiveContainer width="100%" height={300}>
                        <BarChart data={particleSizeData}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis dataKey="range" label={{ value: 'Diameter Range (nm)', position: 'insideBottom', offset: -5 }} />
                          <YAxis label={{ value: 'Count', angle: -90, position: 'insideLeft' }} />
                          <Tooltip />
                          <Bar dataKey="count" fill="#8884d8" />
                        </BarChart>
                      </ResponsiveContainer>
                    </>
                  ) : (
                    <Alert>
                      <AlertCircle className="h-4 w-4" />
                      <AlertTitle>No Analysis</AlertTitle>
                      <AlertDescription>
                        Acquire an image first, then run particle detection
                      </AlertDescription>
                    </Alert>
                  )}
                </CardContent>
              </Card>
            )}

            {selectedTechnique === 'TEM' && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-lg">Diffraction Analysis</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <h4 className="font-semibold mb-2">FFT Pattern</h4>
                      <div className="h-[200px] bg-muted rounded"></div>
                    </div>
                    <div>
                      <h4 className="font-semibold mb-2">d-Spacings</h4>
                      <div className="space-y-2">
                        <div className="flex justify-between">
                          <span>d₁:</span>
                          <span className="font-mono">3.136 Å</span>
                        </div>
                        <div className="flex justify-between">
                          <span>d₂:</span>
                          <span className="font-mono">1.920 Å</span>
                        </div>
                        <div className="flex justify-between">
                          <span>d₃:</span>
                          <span className="font-mono">1.638 Å</span>
                        </div>
                      </div>
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}

            {selectedTechnique === 'AFM' && (
              <>
                <Card>
                  <CardHeader>
                    <CardTitle className="text-lg">3D Surface Visualization</CardTitle>
                  </CardHeader>
                  <CardContent>
                    <div className="h-[400px]">
                      {currentImage && (
                        <Surface3DViewer
                          heightMap={currentImage.data}
                          scanSize={afmParams.scanSize as [number, number]}
                        />
                      )}
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle className="text-lg">Roughness Analysis</CardTitle>
                  </CardHeader>
                  <CardContent>
                    {analysisResults?.roughness ? (
                      <div className="grid grid-cols-2 gap-4">
                        <ResponsiveContainer width="100%" height={200}>
                          <BarChart data={roughnessData}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="parameter" />
                            <YAxis />
                            <Tooltip />
                            <Bar dataKey="value" fill="#82ca9d" />
                          </BarChart>
                        </ResponsiveContainer>
                        
                        <div className="space-y-2">
                          <div className="flex justify-between">
                            <span>Sa (Average):</span>
                            <span className="font-bold">{analysisResults.roughness.Sa.toFixed(2)} nm</span>
                          </div>
                          <div className="flex justify-between">
                            <span>Sq (RMS):</span>
                            <span className="font-bold">{analysisResults.roughness.Sq.toFixed(2)} nm</span>
                          </div>
                          <div className="flex justify-between">
                            <span>Sp (Peak):</span>
                            <span className="font-bold">{analysisResults.roughness.Sp.toFixed(2)} nm</span>
                          </div>
                          <div className="flex justify-between">
                            <span>Sv (Valley):</span>
                            <span className="font-bold">{analysisResults.roughness.Sv.toFixed(2)} nm</span>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <Alert>
                        <Info className="h-4 w-4" />
                        <AlertDescription>
                          No roughness data available
                        </AlertDescription>
                      </Alert>
                    )}
                  </CardContent>
                </Card>
              </>
            )}

            {selectedTechnique === 'Optical' && (
              <Card>
                <CardHeader>
                  <CardTitle className="text-lg">Image Analysis</CardTitle>
                </CardHeader>
                <CardContent>
                  {currentImage ? (
                    <>
                      <div className="grid grid-cols-3 gap-4 mb-4">
                        <Card>
                          <CardContent className="pt-4">
                            <div className="text-2xl font-bold">
                              {opticalParams.magnification}×
                            </div>
                            <p className="text-xs text-muted-foreground">Magnification</p>
                          </CardContent>
                        </Card>
                        <Card>
                          <CardContent className="pt-4">
                            <div className="text-2xl font-bold">
                              {opticalParams.illumination}
                            </div>
                            <p className="text-xs text-muted-foreground">Mode</p>
                          </CardContent>
                        </Card>
                        <Card>
                          <CardContent className="pt-4">
                            <div className="text-2xl font-bold">
                              {opticalParams.aperture.toFixed(2)}
                            </div>
                            <p className="text-xs text-muted-foreground">NA</p>
                          </CardContent>
                        </Card>
                      </div>

                      <Alert>
                        <CheckCircle className="h-4 w-4" />
                        <AlertTitle>Image Acquired</AlertTitle>
                        <AlertDescription>
                          Optical microscopy image captured at {opticalParams.magnification}× magnification
                        </AlertDescription>
                      </Alert>
                    </>
                  ) : (
                    <Alert>
                      <AlertCircle className="h-4 w-4" />
                      <AlertTitle>No Image</AlertTitle>
                      <AlertDescription>
                        Acquire an image to begin analysis
                      </AlertDescription>
                    </Alert>
                  )}
                </CardContent>
              </Card>
            )}
      </div>

      {/* Measurements Section */}
      <div className="grid grid-cols-2 gap-4">
            <Card>
              <CardHeader>
                <CardTitle className="text-lg">Measurement Tools</CardTitle>
                <CardDescription>
                  {currentImage ? 'Click a tool to add measurement' : 'Acquire an image first'}
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-2">
                <Button
                  variant={selectedTool === 'Distance' ? 'default' : 'outline'}
                  className="w-full justify-start"
                  onClick={() => handleToolSelect('Distance')}
                  disabled={!currentImage}
                >
                  <Ruler className="w-4 h-4 mr-2" />
                  Distance
                  {selectedTool === 'Distance' && <span className="ml-auto text-xs">Active</span>}
                </Button>
                <Button
                  variant={selectedTool === 'Area' ? 'default' : 'outline'}
                  className="w-full justify-start"
                  onClick={() => handleToolSelect('Area')}
                  disabled={!currentImage}
                >
                  <Circle className="w-4 h-4 mr-2" />
                  Area
                  {selectedTool === 'Area' && <span className="ml-auto text-xs">Active</span>}
                </Button>
                <Button
                  variant={selectedTool === 'Rectangle ROI' ? 'default' : 'outline'}
                  className="w-full justify-start"
                  onClick={() => handleToolSelect('Rectangle ROI')}
                  disabled={!currentImage}
                >
                  <Square className="w-4 h-4 mr-2" />
                  Rectangle ROI
                  {selectedTool === 'Rectangle ROI' && <span className="ml-auto text-xs">Active</span>}
                </Button>
                <Button
                  variant={selectedTool === 'Profile Line' ? 'default' : 'outline'}
                  className="w-full justify-start"
                  onClick={() => handleToolSelect('Profile Line')}
                  disabled={!currentImage}
                >
                  <PenTool className="w-4 h-4 mr-2" />
                  Profile Line
                  {selectedTool === 'Profile Line' && <span className="ml-auto text-xs">Active</span>}
                </Button>
                <Button
                  variant={selectedTool === 'Point Analysis' ? 'default' : 'outline'}
                  className="w-full justify-start"
                  onClick={() => handleToolSelect('Point Analysis')}
                  disabled={!currentImage}
                >
                  <Crosshair className="w-4 h-4 mr-2" />
                  Point Analysis
                  {selectedTool === 'Point Analysis' && <span className="ml-auto text-xs">Active</span>}
                </Button>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <div className="flex items-center justify-between">
                  <div>
                    <CardTitle className="text-lg">Recent Measurements</CardTitle>
                    <CardDescription>{measurements.length} measurement{measurements.length !== 1 ? 's' : ''}</CardDescription>
                  </div>
                  {measurements.length > 0 && (
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={clearMeasurements}
                    >
                      <Eraser className="w-4 h-4 mr-1" />
                      Clear
                    </Button>
                  )}
                </div>
              </CardHeader>
              <CardContent>
                {measurements.length > 0 ? (
                  <div className="space-y-2 text-sm max-h-[300px] overflow-y-auto">
                    {measurements.map((measurement) => (
                      <div
                        key={measurement.id}
                        className="flex justify-between items-center p-2 bg-muted rounded hover:bg-muted/80 transition-colors"
                      >
                        <div className="flex flex-col">
                          <span className="font-medium">{measurement.type}</span>
                          <span className="text-xs text-muted-foreground">
                            {measurement.timestamp.toLocaleTimeString()}
                          </span>
                        </div>
                        <span className="font-mono font-bold">
                          {measurement.value.toFixed(measurement.unit === 'nm²' || measurement.unit === 'counts' ? 0 : 1)} {measurement.unit}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-center py-8 text-muted-foreground">
                    <Ruler className="w-12 h-12 mx-auto mb-2 opacity-20" />
                    <p className="text-sm">No measurements yet</p>
                    <p className="text-xs mt-1">
                      {currentImage ? 'Select a tool above to start measuring' : 'Acquire an image to begin'}
                    </p>
                  </div>
                )}
              </CardContent>
            </Card>
      </div>

      {/* Results Section */}
      <Card>
            <CardHeader>
              <div className="flex items-center justify-between">
                <CardTitle className="text-lg">Analysis Report</CardTitle>
                <div className="flex gap-2">
                  <Button size="sm" variant="outline">
                    <Save className="w-4 h-4 mr-2" />
                    Save
                  </Button>
                  <Button size="sm" variant="outline">
                    <FileText className="w-4 h-4 mr-2" />
                    Export PDF
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                <div>
                  <h3 className="font-semibold mb-2">Sample Information</h3>
                  <dl className="grid grid-cols-2 gap-2 text-sm">
                    <dt className="text-muted-foreground">Sample ID:</dt>
                    <dd>DEMO-001</dd>
                    <dt className="text-muted-foreground">Technique:</dt>
                    <dd>{selectedTechnique}</dd>
                    <dt className="text-muted-foreground">Date:</dt>
                    <dd>{new Date().toISOString().split('T')[0]}</dd>
                    <dt className="text-muted-foreground">Operator:</dt>
                    <dd>Lab User</dd>
                  </dl>
                </div>

                <Separator />

                <div>
                  <h3 className="font-semibold mb-2">Key Results</h3>
                  {selectedTechnique === 'SEM' && (
                    <ul className="space-y-1 text-sm">
                      <li>• Particle count: 20</li>
                      <li>• Mean diameter: 35.2 ± 8.4 nm</li>
                      <li>• Circularity: 0.85 ± 0.12</li>
                      <li>• Size uniformity: 76%</li>
                    </ul>
                  )}
                  {selectedTechnique === 'TEM' && (
                    <ul className="space-y-1 text-sm">
                      <li>• Crystal structure: FCC</li>
                      <li>• Lattice parameter: 3.615 Å</li>
                      <li>• Defect density: Low</li>
                      <li>• Sample thickness: ~50 nm</li>
                    </ul>
                  )}
                  {selectedTechnique === 'AFM' && (
                    <ul className="space-y-1 text-sm">
                      <li>• Sa roughness: 2.5 nm</li>
                      <li>• Sq roughness: 3.2 nm</li>
                      <li>• Peak-to-valley: 15.7 nm</li>
                      <li>• Grain size: 45 ± 12 nm</li>
                    </ul>
                  )}
                  {selectedTechnique === 'Optical' && (
                    <ul className="space-y-1 text-sm">
                      <li>• Magnification: {opticalParams.magnification}×</li>
                      <li>• Illumination: {opticalParams.illumination}</li>
                      <li>• Resolution: {(0.61 * 0.55 / opticalParams.aperture).toFixed(2)} μm</li>
                      <li>• Field of view: {(2560 / opticalParams.magnification).toFixed(0)} μm</li>
                    </ul>
                  )}
                </div>

                <Separator />

                <Alert>
                  <CheckCircle className="h-4 w-4" />
                  <AlertTitle>Analysis Complete</AlertTitle>
                  <AlertDescription>
                    All measurements have been processed successfully
                  </AlertDescription>
                </Alert>
            </div>
          </CardContent>
        </Card>
    </div>
  );
};

// Main Session 10 Component
const Session10MicroscopyInterface: React.FC = () => {
  return (
    <div className="container mx-auto p-6 space-y-6">
      <DemoBanner message="Demo data — no microscopy backend is deployed; the images/metrics shown are generated locally for illustration." />
      {/* Session Header */}
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <div>
              <CardTitle className="text-2xl font-bold">
                Session 10: Microscopy Analysis
              </CardTitle>
              <CardDescription className="mt-2">
                SEM, TEM, and AFM imaging with automated analysis
              </CardDescription>
            </div>
            <div className="flex gap-2">
              <Badge>Morphology</Badge>
              <Badge>Structure</Badge>
              <Badge>Surface</Badge>
              <Badge>Composition</Badge>
            </div>
          </div>
        </CardHeader>
      </Card>

      {/* Main Interface */}
      <MicroscopyInterface />

      {/* Session Footer */}
      <Card>
        <CardContent className="pt-6">
          <div className="flex items-center justify-between">
            <div className="space-y-1">
              <p className="text-sm text-muted-foreground">Session Progress</p>
              <Progress value={100} className="w-[200px]" />
            </div>
            <div className="text-sm text-muted-foreground">
              Platform Completion: 62.5% (10/16 sessions)
            </div>
          </div>
        </CardContent>
      </Card>
    </div>
  );
};

export default Session10MicroscopyInterface;
