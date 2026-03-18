"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  Upload,
  Sparkles,
  ArrowRight,
  RefreshCcw,
  Download,
  Heart,
  Camera,
  ShieldCheck,
  ImagePlus,
  CheckCircle2,
  ScanFace,
  Loader2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { toPng } from "html-to-image";

type UploadImage = {
  name: string;
  src: string;
  width?: number;
  height?: number;
};

type Point3 = {
  x: number;
  y: number;
  z: number;
};

type FaceAnalysis = {
  normalizedLandmarks: Point3[];
  blendshapeMap: Record<string, number>;
  faceArea: number;
};

type Result = {
  total: number;
  eye: number;
  mouth: number;
  smile: number;
  contour: number;
  vibe: number;
  summary: string;
  fatherTrait: string;
  detail: string[];
  methodLabel: string;
  scoreMeaning: string;
  canDo: string[];
  cannotDo: string[];
};

type FaceLandmarkerLike = {
  detect: (image: HTMLImageElement) => any;
};

type TasksVisionModule = {
  FaceLandmarker: {
    createFromOptions: (vision: unknown, options: Record<string, unknown>) => Promise<FaceLandmarkerLike>;
  };
  FilesetResolver: {
    forVisionTasks: (root: string) => Promise<unknown>;
  };
};

const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, n));
const round = (n: number) => Math.round(n);
const avg = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(arr.length, 1);

const MEDIAPIPE_WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm";
const FACE_LANDMARKER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
const LEFT_EYE = [33, 133, 160, 159, 158, 157, 173, 246, 163, 144, 145, 153, 154, 155];
const RIGHT_EYE = [263, 362, 387, 386, 385, 384, 398, 466, 390, 373, 374, 380, 381, 382];
const EYE_INDICES = [...LEFT_EYE, ...RIGHT_EYE];
const LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const RIGHT_BROW = [336, 296, 334, 293, 300, 285, 295, 282, 283, 276];
const MOUTH_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78];
const NOSE_INDICES = [1, 4, 5, 6, 19, 94, 97, 2, 98, 168, 197, 195, 5];
const VIBE_INDICES = Array.from(new Set([...EYE_INDICES, ...LEFT_BROW, ...RIGHT_BROW, ...MOUTH_INDICES, ...NOSE_INDICES]));

const SMILE_BLENDSHAPES = [
  "mouthSmileLeft",
  "mouthSmileRight",
  "mouthDimpleLeft",
  "mouthDimpleRight",
  "cheekSquintLeft",
  "cheekSquintRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "jawOpen",
  "mouthStretchLeft",
  "mouthStretchRight",
  "mouthFrownLeft",
  "mouthFrownRight",
];

const EYE_BLENDSHAPES = [
  "eyeBlinkLeft",
  "eyeBlinkRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "browDownLeft",
  "browDownRight",
];

const VIBE_BLENDSHAPES = [
  "mouthSmileLeft",
  "mouthSmileRight",
  "eyeSquintLeft",
  "eyeSquintRight",
  "cheekSquintLeft",
  "cheekSquintRight",
  "jawOpen",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthPucker",
  "browInnerUp",
  "browDownLeft",
  "browDownRight",
];

const NON_FATAL_MEDIAPIPE_LOG = "Created TensorFlow Lite XNNPACK delegate for CPU";

const loadImage = (src: string): Promise<HTMLImageElement> =>
  new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });

const readFile = async (file: File): Promise<UploadImage> => {
  const src = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
  const img = await loadImage(src);
  return { name: file.name, src, width: img.width, height: img.height };
};

const seedFromString = (text: string) => {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h >>> 0);
};

const pointDistance = (a: Point3, b: Point3) => Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2);
const rotate2D = (x: number, y: number, angle: number) => ({
  x: x * Math.cos(angle) - y * Math.sin(angle),
  y: x * Math.sin(angle) + y * Math.cos(angle),
});

const scoreFromDifference = (difference: number, tolerance: number, min = 55, max = 98) => {
  const normalized = clamp(1 - difference / tolerance, 0, 1);
  return round(min + normalized * (max - min));
};

const getBlendshapeValue = (map: Record<string, number>, key: string) => map[key] ?? 0;

const normalizeLandmarks = (landmarks: Point3[]): Point3[] => {
  const leftEyeOuter = landmarks[33];
  const rightEyeOuter = landmarks[263];
  const center = {
    x: (leftEyeOuter.x + rightEyeOuter.x) / 2,
    y: (leftEyeOuter.y + rightEyeOuter.y) / 2,
    z: (leftEyeOuter.z + rightEyeOuter.z) / 2,
  };
  const eyeDistance = Math.max(pointDistance(leftEyeOuter, rightEyeOuter), 0.0001);
  const angle = -Math.atan2(rightEyeOuter.y - leftEyeOuter.y, rightEyeOuter.x - leftEyeOuter.x);

  return landmarks.map((point) => {
    const translatedX = (point.x - center.x) / eyeDistance;
    const translatedY = (point.y - center.y) / eyeDistance;
    const translatedZ = (point.z - center.z) / eyeDistance;
    const rotated = rotate2D(translatedX, translatedY, angle);
    return { x: rotated.x, y: rotated.y, z: translatedZ };
  });
};

const regionDifference = (a: Point3[], b: Point3[], indices: number[]) => avg(indices.map((index) => pointDistance(a[index], b[index])));

const blendshapeDifference = (a: Record<string, number>, b: Record<string, number>, keys: string[]) => {
  const diffs = keys.map((key) => Math.abs(getBlendshapeValue(a, key) - getBlendshapeValue(b, key)));
  return Math.sqrt(avg(diffs.map((value) => value ** 2)));
};

const withSuppressedMediapipeNoise = async <T,>(fn: () => Promise<T>): Promise<T> => {
  const originalError = console.error;
  const originalWarn = console.warn;

  const swallow = (first: unknown, ...rest: unknown[]) => {
    const message = [first, ...rest].map((v) => String(v)).join(" ");
    if (message.includes(NON_FATAL_MEDIAPIPE_LOG)) return;
    originalError(first, ...rest);
  };

  const swallowWarn = (first: unknown, ...rest: unknown[]) => {
    const message = [first, ...rest].map((v) => String(v)).join(" ");
    if (message.includes(NON_FATAL_MEDIAPIPE_LOG)) return;
    originalWarn(first, ...rest);
  };

  console.error = swallow;
  console.warn = swallowWarn;
  try {
    return await fn();
  } finally {
    console.error = originalError;
    console.warn = originalWarn;
  }
};

const buildResult = (father: FaceAnalysis, child: FaceAnalysis, seedSource: string): Result => {
  const seed = seedFromString(seedSource);
  const nudge = (offset: number) => ((seed >> offset) & 3) - 1;

  const eyeShape = scoreFromDifference(regionDifference(father.normalizedLandmarks, child.normalizedLandmarks, EYE_INDICES), 0.2, 58, 98);
  const eyeExpression = scoreFromDifference(blendshapeDifference(father.blendshapeMap, child.blendshapeMap, EYE_BLENDSHAPES), 0.28, 56, 95);
  const eye = clamp(round(eyeShape * 0.72 + eyeExpression * 0.28 + nudge(2)), 55, 98);

  const mouthShape = scoreFromDifference(regionDifference(father.normalizedLandmarks, child.normalizedLandmarks, MOUTH_INDICES), 0.24, 58, 98);
  const mouthExpression = scoreFromDifference(
    blendshapeDifference(father.blendshapeMap, child.blendshapeMap, ["mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthStretchLeft", "mouthStretchRight"]),
    0.25,
    56,
    94
  );
  const mouth = clamp(round(mouthShape * 0.76 + mouthExpression * 0.24 + nudge(5)), 55, 98);

  const smileExpression = scoreFromDifference(blendshapeDifference(father.blendshapeMap, child.blendshapeMap, SMILE_BLENDSHAPES), 0.32, 58, 98);
  const smileLandmarks = scoreFromDifference(
    regionDifference(father.normalizedLandmarks, child.normalizedLandmarks, [61, 291, 13, 14, 78, 308, 81, 178, 311, 402]),
    0.22,
    58,
    96
  );
  const smile = clamp(round(smileExpression * 0.68 + smileLandmarks * 0.32 + nudge(8)), 55, 98);

  const contour = clamp(
    round(
      scoreFromDifference(regionDifference(father.normalizedLandmarks, child.normalizedLandmarks, FACE_OVAL), 0.26, 58, 97) * 0.84 +
        scoreFromDifference(Math.abs(father.faceArea - child.faceArea), 0.1, 56, 92) * 0.16 +
        nudge(11)
    ),
    55,
    98
  );

  const vibeShape = scoreFromDifference(regionDifference(father.normalizedLandmarks, child.normalizedLandmarks, VIBE_INDICES), 0.21, 58, 97);
  const vibeExpression = scoreFromDifference(blendshapeDifference(father.blendshapeMap, child.blendshapeMap, VIBE_BLENDSHAPES), 0.3, 58, 97);
  const vibe = clamp(round(vibeShape * 0.46 + vibeExpression * 0.54 + nudge(14)), 55, 98);

  const total = clamp(round(eye * 0.22 + mouth * 0.18 + smile * 0.25 + contour * 0.18 + vibe * 0.17), 55, 98);

  const metrics = [
    { key: "eye", label: "目元", value: eye, detail: "目の位置関係とまぶた・眉の動き方が近いです" },
    { key: "mouth", label: "口元", value: mouth, detail: "口角や唇まわりの形に共通点があります" },
    { key: "smile", label: "笑顔", value: smile, detail: "笑ったときの表情筋の使い方がよく似ています" },
    { key: "contour", label: "輪郭", value: contour, detail: "顔の外形と全体の骨格感に近さがあります" },
    { key: "vibe", label: "雰囲気", value: vibe, detail: "表情全体の空気感や印象が自然と重なります" },
  ].sort((a, b) => b.value - a.value);

  const top = metrics[0];
  const second = metrics[1];

  const summaryOptions = [
    `一番似ていたのは${top.label}。顔のつくりだけでなく、表情の出方にも親子らしさが見えます。`,
    `${top.label}に、お父さんらしさが自然と受け継がれています。`,
    `見た目以上に、${top.label}の動き方に共通点がありました。`,
  ];

  const traitOptions: Record<string, string[]> = {
    eye: ["父譲りの笑い目", "目元のやわらかさを受け継いでいる", "視線まわりの表情がよく似ている"],
    mouth: ["父譲りの口角", "笑ったときの口元がそっくり", "表情の締めくくり方が似ている"],
    smile: ["父譲りの笑顔", "笑顔の出方が自然と重なる", "楽しそうな表情の作り方が近い"],
    contour: ["父譲りの顔立ち", "輪郭のまとまり方に共通点", "静かに似ている骨格感"],
    vibe: ["父譲りの雰囲気", "表情のやさしさが似ている", "並ぶと伝わる親子の空気感"],
  };

  return {
    total,
    eye,
    mouth,
    smile,
    contour,
    vibe,
    summary: summaryOptions[seed % summaryOptions.length],
    fatherTrait: traitOptions[top.key][seed % traitOptions[top.key].length],
    detail: [top.detail, second.detail, `特に${top.label}と${second.label}に親子らしい近さが見られました。`],
    methodLabel: "478 landmark + face blendshape analysis",
    scoreMeaning: "この数値は、顔ランドマークと表情特徴の共通点をもとにした“似ている指数”です。遺伝や血縁の強さを示すものではありません。",
    canDo: [
      "顔の輪郭・目元・口元・笑顔の出方など、見た目の共通点を比較できます。",
      "どのパーツに似た傾向があるかを、部位ごとに表示できます。",
      "結果を父の日向けの言葉に変換して、カードとして保存できます。",
    ],
    cannotDo: [
      "遺伝的関係そのものを判定することはできません。",
      "この指数は、科学的に校正された“親子度”や血縁確率ではありません。",
      "角度・照明・表情・画質の影響を完全には取り除けません。",
    ],
  };
};

const scoreTone = (score: number) => {
  if (score >= 90) return "かなり似てる";
  if (score >= 80) return "よく似てる";
  if (score >= 70) return "似てるポイントが多い";
  return "じっくり見ると似てる";
};

const runSelfTests = () => {
  const identicalA: Point3[] = Array.from({ length: 500 }, (_, i) => ({ x: i / 1000, y: i / 1000, z: 0 }));
  const identicalB: Point3[] = Array.from({ length: 500 }, (_, i) => ({ x: i / 1000, y: i / 1000, z: 0 }));
  const differentB: Point3[] = Array.from({ length: 500 }, (_, i) => ({ x: i / 1000 + 0.2, y: i / 1000, z: 0 }));

  console.assert(scoreFromDifference(0, 0.2, 55, 98) === 98, "scoreFromDifference should return max for identical values");
  console.assert(regionDifference(identicalA, identicalB, [0, 1, 2]) === 0, "regionDifference should be zero for identical points");
  console.assert(regionDifference(identicalA, differentB, [0, 1, 2]) > 0, "regionDifference should increase for different points");
  console.assert(scoreTone(95) === "かなり似てる", "scoreTone high band");
  console.assert(scoreTone(75) === "似てるポイントが多い", "scoreTone mid band");

  const sampleResult = buildResult(
    {
      normalizedLandmarks: identicalA,
      blendshapeMap: { mouthSmileLeft: 0.5, mouthSmileRight: 0.5 },
      faceArea: 0.3,
    },
    {
      normalizedLandmarks: identicalB,
      blendshapeMap: { mouthSmileLeft: 0.5, mouthSmileRight: 0.5 },
      faceArea: 0.3,
    },
    "sample-seed"
  );

  console.assert(sampleResult.methodLabel.length > 0, "methodLabel should exist");
  console.assert(sampleResult.canDo.length > 0, "canDo should exist");
  console.assert(sampleResult.cannotDo.length > 0, "cannotDo should exist");
  console.assert(sampleResult.scoreMeaning.includes("似ている指数"), "scoreMeaning should explain the score");
};

const FileUpload = ({
  title,
  description,
  image,
  onChange,
}: {
  title: string;
  description: string;
  image: UploadImage | null;
  onChange: (file: File) => void;
}) => (
  <label className="group block cursor-pointer">
    <Card className="h-full rounded-3xl border-slate-200 bg-white/90 shadow-sm transition-all duration-300 group-hover:-translate-y-0.5 group-hover:shadow-lg">
      <CardContent className="p-5">
        <div className="mb-4 flex items-center gap-2">
          <div className="rounded-2xl bg-slate-100 p-2 text-slate-700">
            <ImagePlus className="h-5 w-5" />
          </div>
          <div>
            <div className="font-semibold text-slate-900">{title}</div>
            <div className="text-sm text-slate-500">{description}</div>
          </div>
        </div>
        <div className="overflow-hidden rounded-2xl border border-dashed border-slate-200 bg-slate-50">
          {image ? (
            <div className="relative aspect-[4/5] w-full">
              <img src={image.src} alt={title} className="h-full w-full object-cover" />
              <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/60 to-transparent p-3 text-sm text-white">{image.name}</div>
            </div>
          ) : (
            <div className="flex aspect-[4/5] w-full flex-col items-center justify-center gap-3 px-6 text-center text-slate-500">
              <Upload className="h-8 w-8" />
              <div className="text-sm leading-relaxed">
                JPG / PNG をアップロード
                <br />
                1人の顔が大きく写っている写真がおすすめ
              </div>
            </div>
          )}
        </div>
        <input
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) onChange(file);
          }}
        />
      </CardContent>
    </Card>
  </label>
);

export default function ChichiniteruPrototype() {
  const [fatherImage, setFatherImage] = useState<UploadImage | null>(null);
  const [childImage, setChildImage] = useState<UploadImage | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<Result | null>(null);
  const [screen, setScreen] = useState<"hero" | "upload" | "result">("hero");
  const [engineState, setEngineState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [engineError, setEngineError] = useState<string | null>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const landmarkerRef = useRef<FaceLandmarkerLike | null>(null);
  const landmarkerPromiseRef = useRef<Promise<FaceLandmarkerLike> | null>(null);

  useEffect(() => {
    runSelfTests();
  }, []);

  const ready = !!fatherImage && !!childImage;

  const analysisLines = useMemo(
    () => [
      "顔ランドマークモデルを読み込んでいます…",
      "目元・口元・輪郭の位置関係を取得しています…",
      "笑顔のブレンドシェイプを比較しています…",
      "父の日カードに整形しています…",
    ],
    []
  );

  const loadTasksVisionModule = async (): Promise<TasksVisionModule> => {
    const mod = (await import("@mediapipe/tasks-vision")) as unknown as TasksVisionModule;
    return mod;
  };

  const getFaceLandmarker = async () => {
    if (landmarkerRef.current) return landmarkerRef.current;
    if (landmarkerPromiseRef.current) return landmarkerPromiseRef.current;

    landmarkerPromiseRef.current = withSuppressedMediapipeNoise(async () => {
      setEngineState("loading");
      setEngineError(null);

      const { FaceLandmarker, FilesetResolver } = await loadTasksVisionModule();
      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT);

      const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: FACE_LANDMARKER_MODEL,
          delegate: "CPU",
        },
        runningMode: "IMAGE",
        numFaces: 1,
        minFaceDetectionConfidence: 0.5,
        minFacePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });

      landmarkerRef.current = faceLandmarker;
      setEngineState("ready");
      return faceLandmarker;
    });

    try {
      return await landmarkerPromiseRef.current;
    } catch (error) {
      console.error(error);
      setEngineState("error");
      setEngineError("顔解析モデルの読み込みに失敗しました。ネットワーク接続を確認して再度お試しください。");
      landmarkerPromiseRef.current = null;
      throw error;
    }
  };

  const detectFaceFromImage = async (image: UploadImage, label: string): Promise<FaceAnalysis> => {
    const faceLandmarker = await getFaceLandmarker();
    const htmlImage = await loadImage(image.src);

    const detection = await withSuppressedMediapipeNoise(async () => faceLandmarker.detect(htmlImage));
    const landmarksRaw = detection?.faceLandmarks?.[0];

    if (!landmarksRaw || landmarksRaw.length < 100) {
      throw new Error(`${label}の写真で顔を検出できませんでした。1人の顔が大きく写った写真でお試しください。`);
    }

    const landmarks = landmarksRaw.map((point: any) => ({ x: point.x, y: point.y, z: point.z }));
    const normalizedLandmarks = normalizeLandmarks(landmarks);

    const blendshapeMap: Record<string, number> = {};
    const categories = detection?.faceBlendshapes?.[0]?.categories ?? [];
    categories.forEach((category: any) => {
      blendshapeMap[category.categoryName] = category.score;
    });

    const xs = landmarks.map((point: Point3) => point.x);
    const ys = landmarks.map((point: Point3) => point.y);
    const faceArea = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));

    return {
      normalizedLandmarks,
      blendshapeMap,
      faceArea,
    };
  };

  const handleAnalyze = async () => {
    if (!fatherImage || !childImage) return;
    setIsAnalyzing(true);
    setResult(null);
    setProgress(8);

    let timer: number | null = null;

    try {
      const progressSteps = [14, 28, 44, 61, 78, 90];
      let index = 0;
      timer = window.setInterval(() => {
        setProgress(progressSteps[Math.min(index, progressSteps.length - 1)]);
        index += 1;
      }, 380);

      const [fatherFace, childFace] = await Promise.all([
        detectFaceFromImage(fatherImage, "お父さん"),
        detectFaceFromImage(childImage, "子ども"),
      ]);

      setProgress(100);

      const nextResult = buildResult(fatherFace, childFace, `${fatherImage.name}-${childImage.name}-${fatherImage.width}-${childImage.width}`);

      await new Promise((resolve) => setTimeout(resolve, 350));
      setResult(nextResult);
      setScreen("result");
    } catch (error) {
      console.error(error);
      const message = error instanceof Error ? error.message : "解析に失敗しました。別の写真でお試しください。";
      alert(message);
    } finally {
      if (timer) window.clearInterval(timer);
      setIsAnalyzing(false);
    }
  };

  const downloadCard = async () => {
    if (!cardRef.current) return;
    const dataUrl = await toPng(cardRef.current, { cacheBust: true, pixelRatio: 2 });
    const a = document.createElement("a");
    a.href = dataUrl;
    a.download = "chichiniteru-card.png";
    a.click();
  };

  const metricRows = result
    ? [
        { label: "目元", value: result.eye },
        { label: "口元", value: result.mouth },
        { label: "笑顔", value: result.smile },
        { label: "輪郭", value: result.contour },
        { label: "雰囲気", value: result.vibe },
      ]
    : [];

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top_left,_rgba(186,230,253,0.45),_transparent_35%),radial-gradient(circle_at_top_right,_rgba(191,219,254,0.35),_transparent_28%),linear-gradient(180deg,_#f8fbff_0%,_#eef6ff_100%)] text-slate-900">
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
        <div className="mb-8 flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="rounded-2xl bg-white p-2.5 shadow-sm ring-1 ring-slate-200">
              <Heart className="h-5 w-5 text-slate-700" />
            </div>
            <div>
              <div className="text-sm font-medium text-slate-500">公開向け父の日体験プロトタイプ</div>
              <div className="text-lg font-semibold">ちちにてる</div>
            </div>
          </div>
          <Badge className="rounded-full bg-slate-900 px-3 py-1 text-white hover:bg-slate-900">Prototype / Honest Mode</Badge>
        </div>

        <AnimatePresence mode="wait">
          {screen === "hero" && (
            <motion.div
              key="hero"
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -18 }}
              transition={{ duration: 0.4 }}
              className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr]"
            >
              <Card className="overflow-hidden rounded-[32px] border-slate-200 bg-white/85 shadow-xl shadow-sky-100/40 backdrop-blur">
                <CardContent className="p-8 sm:p-10">
                  <Badge className="mb-4 rounded-full bg-sky-100 text-sky-900 hover:bg-sky-100">笑い方は、似る。</Badge>
                  <h1 className="max-w-3xl text-4xl font-bold tracking-tight text-slate-950 sm:text-5xl">
                    父と子の“似ている”を見つける、
                    <span className="text-sky-700">本解析版プロトタイプ</span>
                  </h1>
                  <p className="mt-5 max-w-2xl text-base leading-8 text-slate-600 sm:text-lg">
                    MediaPipe の顔ランドマーク解析を使って、輪郭・目元・口元・笑顔の出方を比較。
                    ただし表示する数値は“遺伝判定”ではなく、写真上の共通点をもとにした似ている指数です。
                  </p>

                  <div className="mt-8 flex flex-wrap gap-3">
                    <Button className="h-12 rounded-2xl px-5 text-base" onClick={() => setScreen("upload")}>
                      写真で試す
                      <ArrowRight className="ml-2 h-4 w-4" />
                    </Button>
                  </div>

                  <div className="mt-10 grid gap-4 sm:grid-cols-3">
                    {[
                      { icon: Camera, title: "写真を入れる", text: "父と子それぞれの顔写真を選ぶ" },
                      { icon: ScanFace, title: "本当に顔を解析", text: "478点のランドマークと表情係数を比較" },
                      { icon: Download, title: "カードで残す", text: "父の日に送りたくなる形へ" },
                    ].map((item) => (
                      <div key={item.title} className="rounded-3xl bg-slate-50 p-4 ring-1 ring-slate-200">
                        <item.icon className="mb-3 h-5 w-5 text-slate-700" />
                        <div className="font-semibold text-slate-900">{item.title}</div>
                        <div className="mt-1 text-sm leading-6 text-slate-600">{item.text}</div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>

              <div className="grid gap-6">
                <Card className="rounded-[32px] border-slate-200 bg-slate-900 text-white shadow-xl shadow-slate-200/30">
                  <CardHeader>
                    <CardTitle className="text-2xl">設計の構造</CardTitle>
                    <CardDescription className="text-slate-300">UI と解析ロジックを分離しているので、後で精度改善しやすい構成です。</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    {[
                      "UI 層：アップロード / 解析中 / 結果 / カード保存",
                      "解析層：MediaPipe で顔ランドマークと表情係数を取得",
                      "判定層：輪郭・目元・口元・笑顔・雰囲気ごとに類似度を計算",
                      "表現層：結果を“父譲りポイント”の言葉に変換",
                    ].map((line) => (
                      <div key={line} className="flex items-start gap-3 rounded-2xl bg-white/5 p-3 ring-1 ring-white/10">
                        <CheckCircle2 className="mt-0.5 h-5 w-5 text-sky-300" />
                        <p className="text-sm leading-6 text-slate-100">{line}</p>
                      </div>
                    ))}
                  </CardContent>
                </Card>

                <Card className="rounded-[32px] border-slate-200 bg-white/85 shadow-xl shadow-sky-100/40">
                  <CardHeader>
                    <CardTitle className="text-xl">このアプリができること / まだできないこと</CardTitle>
                    <CardDescription className="text-slate-600">誠実に伝えるための前提を、最初からUIに入れています。</CardDescription>
                  </CardHeader>
                  <CardContent className="grid gap-4 sm:grid-cols-2">
                    <div className="rounded-3xl bg-slate-50 p-4 ring-1 ring-slate-200">
                      <div className="mb-2 text-sm font-semibold text-slate-900">できること</div>
                      <div className="space-y-2 text-sm leading-6 text-slate-600">
                        <div>・顔の共通点を比較する</div>
                        <div>・似ている部位を見せる</div>
                        <div>・父の日向けの言葉に変換する</div>
                      </div>
                    </div>
                    <div className="rounded-3xl bg-amber-50 p-4 ring-1 ring-amber-200">
                      <div className="mb-2 text-sm font-semibold text-slate-900">まだできないこと</div>
                      <div className="space-y-2 text-sm leading-6 text-slate-700">
                        <div>・遺伝や血縁の判定</div>
                        <div>・科学的な“親子度”の証明</div>
                        <div>・撮影条件の影響の完全除去</div>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <Card className="rounded-[32px] border-slate-200 bg-white/85 shadow-xl shadow-sky-100/40">
                  <CardHeader>
                    <CardTitle className="flex items-center gap-2 text-xl">
                      {engineState === "loading" ? <Loader2 className="h-5 w-5 animate-spin text-slate-700" /> : <ShieldCheck className="h-5 w-5 text-slate-700" />}
                      解析エンジンの状態
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <p className="text-sm leading-7 text-slate-600">
                      {engineState === "idle" && "初回の解析時に顔解析モデルを読み込みます。CPU delegate を明示して、環境差で落ちにくい構成にしています。"}
                      {engineState === "loading" && "顔解析モデルを読み込んでいます…"}
                      {engineState === "ready" && "顔解析モデルの準備ができています。"}
                      {engineState === "error" && (engineError ?? "モデルの読み込みに失敗しました。")}
                    </p>
                  </CardContent>
                </Card>
              </div>
            </motion.div>
          )}

          {screen === "upload" && (
            <motion.div
              key="upload"
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -18 }}
              transition={{ duration: 0.35 }}
              className="grid gap-6 lg:grid-cols-[1.2fr_0.8fr]"
            >
              <Card className="rounded-[32px] border-slate-200 bg-white/88 shadow-xl shadow-sky-100/40">
                <CardHeader className="pb-2">
                  <Badge className="mb-2 w-fit rounded-full bg-sky-100 text-sky-900 hover:bg-sky-100">STEP 1</Badge>
                  <CardTitle className="text-3xl">父と子の写真を選ぶ</CardTitle>
                  <CardDescription className="text-base leading-7 text-slate-600">
                    正面か、顔が大きく写った1人写真がおすすめです。実在の人物写真でのみ本解析が動作します。
                  </CardDescription>
                </CardHeader>
                <CardContent className="grid gap-5 p-6 pt-2 sm:grid-cols-2">
                  <FileUpload
                    title="お父さんの写真"
                    description="顔が大きく見える、1人写真推奨"
                    image={fatherImage}
                    onChange={async (file) => {
                      const img = await readFile(file);
                      setFatherImage(img);
                      setResult(null);
                    }}
                  />
                  <FileUpload
                    title="子どもの写真"
                    description="正面または笑顔の1人写真推奨"
                    image={childImage}
                    onChange={async (file) => {
                      const img = await readFile(file);
                      setChildImage(img);
                      setResult(null);
                    }}
                  />
                </CardContent>
              </Card>

              <div className="grid gap-6">
                <Card className="rounded-[32px] border-slate-200 bg-white/88 shadow-xl shadow-sky-100/40">
                  <CardHeader>
                    <CardTitle className="text-xl">解析されるポイント</CardTitle>
                  </CardHeader>
                  <CardContent className="space-y-3 text-sm leading-7 text-slate-600">
                    <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">顔の輪郭と外形</div>
                    <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">目元と眉の位置関係</div>
                    <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">口元の形と口角の出方</div>
                    <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">笑顔のブレンドシェイプ</div>
                    <div className="rounded-2xl bg-slate-50 p-3 ring-1 ring-slate-200">表情全体の雰囲気</div>
                  </CardContent>
                </Card>

                <Card className="rounded-[32px] border-slate-200 bg-slate-900 text-white shadow-xl shadow-slate-200/30">
                  <CardContent className="p-6">
                    <div className="text-sm text-slate-300">この後の流れ</div>
                    <div className="mt-2 text-2xl font-semibold">顔特徴を比較 → 共通点を発見 → 父の日カード化</div>
                    <div className="mt-3 text-sm leading-6 text-slate-300">※ 出る数値は“似ている指数”であり、遺伝や血縁そのものの判定ではありません。</div>
                    <div className="mt-2 text-sm leading-6 text-slate-300">※ このプロトタイプでは、選択した画像はブラウザ内で解析され、専用サーバーにはアップロードされません。</div>
                    <div className="mt-6 flex flex-wrap gap-3">
                      <Button className="h-12 rounded-2xl bg-white px-5 text-base text-slate-900 hover:bg-white/90" disabled={!ready || isAnalyzing} onClick={handleAnalyze}>
                        {isAnalyzing ? "解析中…" : "似てるを解析する"}
                        <Sparkles className="ml-2 h-4 w-4" />
                      </Button>
                      <Button variant="outline" className="h-12 rounded-2xl border-white/20 bg-white/5 px-5 text-base text-white hover:bg-white/10" onClick={() => setScreen("hero")}>
                        戻る
                      </Button>
                    </div>
                  </CardContent>
                </Card>
              </div>

              <AnimatePresence>
                {isAnalyzing && (
                  <motion.div
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/35 p-4 backdrop-blur-sm"
                  >
                    <Card className="w-full max-w-xl rounded-[32px] border-slate-200 bg-white/95 shadow-2xl">
                      <CardContent className="p-8">
                        <div className="mb-5 flex items-center gap-3">
                          <div className="rounded-2xl bg-sky-100 p-3 text-sky-900">
                            <ScanFace className="h-6 w-6" />
                          </div>
                          <div>
                            <div className="text-xl font-semibold text-slate-950">顔の類似度を解析しています</div>
                            <div className="text-sm text-slate-500">ランドマークと表情特徴を比較中</div>
                          </div>
                        </div>
                        <Progress value={progress} className="h-3 rounded-full" />
                        <div className="mt-4 text-sm leading-7 text-slate-600">{analysisLines[Math.min(Math.floor(progress / 25), analysisLines.length - 1)]}</div>
                      </CardContent>
                    </Card>
                  </motion.div>
                )}
              </AnimatePresence>
            </motion.div>
          )}

          {screen === "result" && result && (
            <motion.div
              key="result"
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -18 }}
              transition={{ duration: 0.35 }}
              className="grid gap-6 lg:grid-cols-[0.9fr_1.1fr]"
            >
              <div className="space-y-6">
                <Card className="rounded-[32px] border-slate-200 bg-white/88 shadow-xl shadow-sky-100/40">
                  <CardHeader>
                    <Badge className="mb-2 w-fit rounded-full bg-sky-100 text-sky-900 hover:bg-sky-100">RESULT</Badge>
                    <CardTitle className="text-3xl">あなたたちの“似ている指数”</CardTitle>
                    <CardDescription className="text-base text-slate-600">{scoreTone(result.total)}</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="mb-4 flex items-end gap-3">
                      <div className="text-7xl font-bold tracking-tight text-slate-950">{result.total}</div>
                      <div className="pb-2 text-xl text-slate-500">index</div>
                    </div>
                    <div className="mb-5 text-xs uppercase tracking-[0.18em] text-slate-400">{result.methodLabel}</div>
                    <div className="space-y-4">
                      {metricRows.map((item) => (
                        <div key={item.label}>
                          <div className="mb-1 flex items-center justify-between text-sm font-medium text-slate-700">
                            <span>{item.label}</span>
                            <span>{item.value}</span>
                          </div>
                          <Progress value={item.value} className="h-2.5 rounded-full" />
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>

                <Card className="rounded-[32px] border-slate-200 bg-slate-900 text-white shadow-xl shadow-slate-200/30">
                  <CardHeader>
                    <CardTitle className="text-2xl">解析コメント</CardTitle>
                    <CardDescription className="text-slate-300">検出した顔特徴を、公開向けに誤解のない言葉へ整理して表示</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="rounded-3xl bg-white/10 p-5 ring-1 ring-white/10">
                      <div className="text-sm text-slate-300">ひとこと</div>
                      <div className="mt-2 text-xl font-semibold leading-8">{result.summary}</div>
                    </div>
                    <div className="rounded-3xl bg-white/10 p-5 ring-1 ring-white/10">
                      <div className="text-sm text-slate-300">父譲りポイント</div>
                      <div className="mt-2 text-xl font-semibold leading-8">{result.fatherTrait}</div>
                    </div>
                    <div className="space-y-2 text-sm leading-7 text-slate-200">
                      {result.detail.map((line) => (
                        <div key={line} className="rounded-2xl bg-white/5 px-4 py-3 ring-1 ring-white/10">
                          {line}
                        </div>
                      ))}
                    </div>
                  </CardContent>
                </Card>
              </div>

              <div className="space-y-6">
                <Card className="rounded-[32px] border-slate-200 bg-white/92 shadow-lg shadow-sky-100/30">
                  <CardHeader>
                    <CardTitle className="text-xl">この結果について</CardTitle>
                    <CardDescription className="text-slate-600">結果の意味と限界を、画面上でそのまま確認できます。</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-5">
                    <div className="rounded-3xl bg-slate-50 p-4 ring-1 ring-slate-200">
                      <div className="text-sm font-semibold text-slate-900">この数値が意味すること</div>
                      <div className="mt-2 text-sm leading-7 text-slate-600">{result.scoreMeaning}</div>
                    </div>
                    <div className="rounded-3xl bg-sky-50 p-4 ring-1 ring-sky-200">
                      <div className="text-sm font-semibold text-slate-900">公開プロトタイプとしての前提</div>
                      <div className="mt-2 text-sm leading-7 text-slate-600">
                        このプロトタイプはブラウザ上で顔特徴を解析するデモです。画像はその場で処理され、専用の保存機能や共有サーバー送信は実装していません。
                      </div>
                    </div>
                    <div className="grid gap-4 sm:grid-cols-2">
                      <div className="rounded-3xl bg-slate-50 p-4 ring-1 ring-slate-200">
                        <div className="mb-2 text-sm font-semibold text-slate-900">このアプリができていること</div>
                        <div className="space-y-2 text-sm leading-6 text-slate-600">
                          {result.canDo.map((line) => (
                            <div key={line}>・{line}</div>
                          ))}
                        </div>
                      </div>
                      <div className="rounded-3xl bg-amber-50 p-4 ring-1 ring-amber-200">
                        <div className="mb-2 text-sm font-semibold text-slate-900">このアプリがまだできていないこと</div>
                        <div className="space-y-2 text-sm leading-6 text-slate-700">
                          {result.cannotDo.map((line) => (
                            <div key={line}>・{line}</div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <div ref={cardRef} className="overflow-hidden rounded-[36px] border border-slate-200 bg-white shadow-2xl shadow-sky-100/50">
                  <div className="relative overflow-hidden bg-[linear-gradient(135deg,_#0f172a_0%,_#1e3a8a_48%,_#0ea5e9_100%)] px-7 py-7 text-white">
                    <div
                      className="absolute inset-0 opacity-25"
                      style={{
                        backgroundImage:
                          "radial-gradient(circle at 20% 20%, white 0, transparent 22%), radial-gradient(circle at 80% 0%, white 0, transparent 25%)",
                      }}
                    />
                    <div className="relative z-10 flex items-center justify-between">
                      <div>
                        <div className="text-sm tracking-[0.22em] text-white/70">FATHER'S DAY</div>
                        <div className="mt-2 text-3xl font-bold">笑い方は、似る。</div>
                      </div>
                      <Badge className="rounded-full bg-white/15 px-3 py-1 text-white hover:bg-white/15">公開プロトタイプ</Badge>
                    </div>
                  </div>

                  <div className="grid gap-5 p-6 sm:grid-cols-[1fr_auto_1fr] sm:p-7">
                    <div className="overflow-hidden rounded-[28px] border border-slate-200 bg-slate-50">
                      {fatherImage && <img src={fatherImage.src} alt="father" className="aspect-[4/5] h-full w-full object-cover" />}
                    </div>
                    <div className="flex items-center justify-center py-2 sm:py-0">
                      <div className="rounded-full bg-sky-100 px-4 py-2 text-sm font-semibold text-sky-900">似ている指数 {result.total}</div>
                    </div>
                    <div className="overflow-hidden rounded-[28px] border border-slate-200 bg-slate-50">
                      {childImage && <img src={childImage.src} alt="child" className="aspect-[4/5] h-full w-full object-cover" />}
                    </div>
                  </div>

                  <div className="grid gap-4 px-6 pb-4 sm:grid-cols-[0.95fr_1.05fr] sm:px-7 sm:pb-4">
                    <div className="rounded-[28px] bg-slate-50 p-5 ring-1 ring-slate-200">
                      <div className="text-sm font-medium text-slate-500">父譲りポイント</div>
                      <div className="mt-2 text-2xl font-bold leading-9 text-slate-950">{result.fatherTrait}</div>
                      <div className="mt-4 text-sm leading-7 text-slate-600">{result.summary}</div>
                    </div>
                    <div className="rounded-[28px] bg-slate-50 p-5 ring-1 ring-slate-200">
                      <div className="mb-4 text-sm font-medium text-slate-500">似ているパーツ</div>
                      <div className="space-y-3">
                        {metricRows.map((item) => (
                          <div key={item.label}>
                            <div className="mb-1 flex items-center justify-between text-sm font-medium text-slate-700">
                              <span>{item.label}</span>
                              <span>{item.value}</span>
                            </div>
                            <div className="h-2 rounded-full bg-slate-200">
                              <div className="h-2 rounded-full bg-slate-900" style={{ width: `${item.value}%` }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="px-6 pb-6 text-[11px] leading-5 text-slate-500 sm:px-7 sm:pb-7">
                    ※ このカードの数値は、顔の共通点をもとにした似ている指数です。遺伝や血縁の強さは判定していません。
                  </div>
                </div>

                <div className="flex flex-wrap gap-3">
                  <Button className="h-12 rounded-2xl px-5 text-base" onClick={downloadCard}>
                    カードを保存する
                    <Download className="ml-2 h-4 w-4" />
                  </Button>
                  <Button variant="outline" className="h-12 rounded-2xl px-5 text-base" onClick={() => setScreen("upload")}>
                    別の写真で試す
                    <RefreshCcw className="ml-2 h-4 w-4" />
                  </Button>
                  <Button variant="outline" className="h-12 rounded-2xl px-5 text-base" onClick={() => setScreen("hero")}>
                    トップへ戻る
                  </Button>
                </div>

                <Card className="rounded-[32px] border-slate-200 bg-white/88 shadow-lg shadow-sky-100/30">
                  <CardContent className="p-5 text-sm leading-7 text-slate-600">
                    ※ このプロトタイプは、写真から顔立ちや表情の共通点を分析する体験設計です。遺伝的関係そのものや血縁の強さを判定するものではありません。
                  </CardContent>
                </Card>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
