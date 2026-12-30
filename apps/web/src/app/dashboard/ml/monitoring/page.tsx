'use client'

/**
 * ML MONITORING DASHBOARD - Combined View
 *
 * Unified dashboard for Anomaly Detection, Drift Monitoring, and Time Series Forecasting
 *
 * @author SPECTRA-Lab Platform Team
 * @date 2024
 */

import React, { useState, useMemo, useEffect, useCallback } from 'react';
import {
  LineChart, Line, ScatterChart, Scatter, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  Area, AreaChart, ComposedChart, ReferenceLine, Cell, RadarChart,
  PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar
} from 'recharts';
import {
  AlertCircle, CheckCircle, TrendingUp, TrendingDown,
  AlertTriangle, Info, Eye, EyeOff, Filter, Calendar, RefreshCw,
  Activity, BarChart3, Clock, Zap
} from 'lucide-react';
import { getAccessToken } from '@/lib/api-client';

// ============================================================================
// DATE FORMATTING HELPERS (Consistent Server/Client Rendering)
// ============================================================================

const formatDateTime = (dateString: string): string => {
  const date = new Date(dateString);
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  const hours = String(date.getHours()).padStart(2, '0');
  const minutes = String(date.getMinutes()).padStart(2, '0');
  const seconds = String(date.getSeconds()).padStart(2, '0');
  return `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
};

const formatDate = (dateString: string | number): string => {
  const date = typeof dateString === 'number' ? new Date(dateString) : new Date(dateString);
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}-${month}-${day}`;
};

const formatTime = (dateString: string): string => {
  const date = new Date(dateString);
  const hours = String(date.getHours()).padStart(2, '0');
  const minutes = String(date.getMinutes()).padStart(2, '0');
  return `${hours}:${minutes}`;
};

// Import types from part 1
interface AnomalyDetection {
  id: number;
  timestamp: string;
  is_anomaly: boolean;
  anomaly_score: number;
  anomaly_type: string;
  features: Record<string, number>;
  feature_contributions: Record<string, number>;
  likely_causes: string[];
  resolved: boolean;
}

interface DriftReport {
  id: number;
  drift_type: string;
  drift_detected: boolean;
  drift_score: number;
  feature_drifts: Record<string, any>;
  recommended_action: string;
  created_at: string;
}

interface TimeSeriesForecast {
  ds: string;
  yhat: number;
  yhat_lower: number;
  yhat_upper: number;
  trend: number;
}

// ============================================================================
// ANOMALY DETECTION MONITOR
// ============================================================================

interface AnomalyMonitorProps {
  anomalies: AnomalyDetection[];
  onResolve: (id: number) => Promise<void>;
  onInvestigate: (id: number) => void;
}

const AnomalyMonitor: React.FC<AnomalyMonitorProps> = ({
  anomalies,
  onResolve,
  onInvestigate
}) => {
  const [filter, setFilter] = useState<'all' | 'unresolved' | 'resolved'>('unresolved');
  const [selectedAnomaly, setSelectedAnomaly] = useState<AnomalyDetection | null>(null);

  const filteredAnomalies = useMemo(() => {
    let filtered = anomalies;
    if (filter === 'unresolved') {
      filtered = anomalies.filter(a => !a.resolved);
    } else if (filter === 'resolved') {
      filtered = anomalies.filter(a => a.resolved);
    }
    return filtered.sort((a, b) =>
      new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime()
    );
  }, [anomalies, filter]);

  const stats = useMemo(() => {
    const total = anomalies.length;
    const unresolved = anomalies.filter(a => !a.resolved).length;
    const last24h = anomalies.filter(a =>
      new Date(a.timestamp).getTime() > Date.now() - 24 * 60 * 60 * 1000
    ).length;

    return { total, unresolved, last24h };
  }, [anomalies]);

  // Anomaly types distribution
  const typeDistribution = useMemo(() => {
    const dist: Record<string, number> = {};
    anomalies.forEach(a => {
      dist[a.anomaly_type] = (dist[a.anomaly_type] || 0) + 1;
    });
    return Object.entries(dist).map(([type, count]) => ({ type, count }));
  }, [anomalies]);

  return (
    <div className="space-y-6">
      {/* Header & Stats */}
      <div>
        <h2 className="text-2xl font-bold text-gray-900">Anomaly Detection</h2>
        <div className="grid grid-cols-3 gap-4 mt-4">
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
            <div className="text-sm text-gray-600">Total Anomalies</div>
            <div className="text-2xl font-bold text-gray-900 mt-1">{stats.total}</div>
          </div>
          <div className="bg-white rounded-lg shadow-sm border border-amber-200 p-4">
            <div className="text-sm text-amber-700">Unresolved</div>
            <div className="text-2xl font-bold text-amber-600 mt-1">{stats.unresolved}</div>
          </div>
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
            <div className="text-sm text-gray-600">Last 24 Hours</div>
            <div className="text-2xl font-bold text-gray-900 mt-1">{stats.last24h}</div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Anomaly List */}
        <div className="lg:col-span-2 space-y-4">
          {/* Filters */}
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
            <div className="flex items-center gap-4">
              <Filter size={16} className="text-gray-400" />
              <div className="flex gap-2">
                {['all', 'unresolved', 'resolved'].map(f => (
                  <button
                    key={f}
                    onClick={() => setFilter(f as any)}
                    className={`px-3 py-1 rounded-lg text-sm font-medium transition-colors ${
                      filter === f
                        ? 'bg-blue-600 text-white'
                        : 'bg-gray-100 text-gray-700 hover:bg-gray-200'
                    }`}
                  >
                    {f.charAt(0).toUpperCase() + f.slice(1)}
                  </button>
                ))}
              </div>
              <div className="ml-auto text-sm text-gray-600">
                {filteredAnomalies.length} anomalies
              </div>
            </div>
          </div>

          {/* Anomaly Cards */}
          <div className="space-y-3 max-h-[600px] overflow-y-auto">
            {filteredAnomalies.map(anomaly => (
              <div
                key={anomaly.id}
                role="button"
                tabIndex={0}
                aria-pressed={selectedAnomaly?.id === anomaly.id}
                aria-label={`Anomaly ${anomaly.id}`}
                className={`bg-white rounded-lg shadow-sm border-2 transition-all cursor-pointer focus:outline-none focus:ring-2 focus:ring-indigo-500 ${
                  selectedAnomaly?.id === anomaly.id
                    ? 'border-blue-500'
                    : anomaly.resolved
                    ? 'border-gray-200'
                    : 'border-amber-200'
                }`}
                onClick={() => setSelectedAnomaly(anomaly)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedAnomaly(anomaly);
                  }
                }}
              >
                <div className="p-4">
                  <div className="flex items-start justify-between mb-3">
                    <div className="flex-1">
                      <div className="flex items-center gap-2 mb-1">
                        <AlertCircle
                          size={18}
                          className={anomaly.resolved ? 'text-gray-400' : 'text-amber-500'}
                        />
                        <span className="font-semibold">Anomaly #{anomaly.id}</span>
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                          anomaly.anomaly_type === 'point' ? 'bg-red-100 text-red-700' :
                          anomaly.anomaly_type === 'contextual' ? 'bg-orange-100 text-orange-700' :
                          'bg-purple-100 text-purple-700'
                        }`}>
                          {anomaly.anomaly_type}
                        </span>
                      </div>
                      <div className="text-xs text-gray-500">
                        {formatDateTime(anomaly.timestamp)}
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-lg font-bold text-amber-600">
                        {anomaly.anomaly_score.toFixed(2)}
                      </div>
                      <div className="text-xs text-gray-500">Score</div>
                    </div>
                  </div>

                  {/* Top Contributing Features */}
                  <div className="mb-3">
                    <div className="text-xs font-medium text-gray-700 mb-1">
                      Top Contributing Features:
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {Object.entries(anomaly.feature_contributions)
                        .sort(([, a], [, b]) => b - a)
                        .slice(0, 3)
                        .map(([feature, contribution]) => (
                          <span
                            key={feature}
                            className="px-2 py-1 bg-gray-100 text-gray-700 rounded text-xs"
                          >
                            {feature}: {contribution.toFixed(2)}
                          </span>
                        ))}
                    </div>
                  </div>

                  {/* Likely Causes */}
                  {anomaly.likely_causes.length > 0 && (
                    <div className="mb-3">
                      <div className="text-xs font-medium text-gray-700 mb-1">
                        Likely Causes:
                      </div>
                      <ul className="text-xs text-gray-600 space-y-1">
                        {anomaly.likely_causes.slice(0, 2).map((cause, idx) => (
                          <li key={idx} className="flex items-start gap-1">
                            <span className="text-gray-400">•</span>
                            <span>{cause}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {/* Actions */}
                  <div className="flex gap-2 pt-3 border-t border-gray-200">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onInvestigate(anomaly.id);
                      }}
                      className="flex-1 px-3 py-1.5 bg-blue-50 text-blue-700 rounded text-xs font-medium hover:bg-blue-100 flex items-center justify-center gap-1"
                    >
                      <Eye size={14} />
                      Investigate
                    </button>
                    {!anomaly.resolved && (
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onResolve(anomaly.id);
                        }}
                        className="flex-1 px-3 py-1.5 bg-green-50 text-green-700 rounded text-xs font-medium hover:bg-green-100 flex items-center justify-center gap-1"
                      >
                        <CheckCircle size={14} />
                        Resolve
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Anomaly Analysis Panel */}
        <div className="space-y-4">
          {/* Type Distribution */}
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
            <h3 className="font-semibold mb-4">Anomaly Types</h3>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={typeDistribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="type" tick={{ fontSize: 11 }} />
                <YAxis />
                <Tooltip />
                <Bar dataKey="count" fill="#f59e0b" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Selected Anomaly Details */}
          {selectedAnomaly && (
            <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
              <h3 className="font-semibold mb-4">Feature Contributions</h3>
              <ResponsiveContainer width="100%" height={300}>
                <RadarChart data={
                  Object.entries(selectedAnomaly.feature_contributions)
                    .slice(0, 6)
                    .map(([feature, value]) => ({
                      feature: feature.length > 15 ? feature.substring(0, 12) + '...' : feature,
                      value: value
                    }))
                }>
                  <PolarGrid stroke="#e5e7eb" />
                  <PolarAngleAxis dataKey="feature" tick={{ fontSize: 10 }} />
                  <PolarRadiusAxis />
                  <Radar
                    name="Contribution"
                    dataKey="value"
                    stroke="#f59e0b"
                    fill="#f59e0b"
                    fillOpacity={0.6}
                  />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          )}

          {/* Timeline */}
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
            <h3 className="font-semibold mb-4">Anomaly Timeline</h3>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={
                anomalies
                  .slice(-20)
                  .map(a => ({
                    timestamp: formatTime(a.timestamp),
                    score: a.anomaly_score,
                    resolved: a.resolved ? 0 : 1
                  }))
              }>
                <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} />
                <YAxis />
                <Tooltip />
                <Line
                  type="monotone"
                  dataKey="score"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                />
                <ReferenceLine y={0.5} stroke="#ef4444" strokeDasharray="3 3" label="Threshold" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// DRIFT MONITORING DASHBOARD
// ============================================================================

interface DriftMonitoringProps {
  reports: DriftReport[];
  onRefresh: () => Promise<void>;
}

const DriftMonitoring: React.FC<DriftMonitoringProps> = ({
  reports,
  onRefresh
}) => {
  const [refreshing, setRefreshing] = useState(false);
  const [selectedReport, setSelectedReport] = useState<DriftReport | null>(null);

  const latestReport = reports[0];

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  // Calculate drift severity
  const driftSeverity = (score: number) => {
    if (score > 0.5) return { level: 'high', color: 'red' };
    if (score > 0.3) return { level: 'medium', color: 'amber' };
    if (score > 0.1) return { level: 'low', color: 'yellow' };
    return { level: 'none', color: 'green' };
  };

  const severity = latestReport ? driftSeverity(latestReport.drift_score) : null;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-gray-900">Model Drift Monitoring</h2>
          <p className="text-sm text-gray-600 mt-1">
            Track distribution shifts and model performance degradation
          </p>
        </div>
        <button
          onClick={handleRefresh}
          disabled={refreshing}
          className="px-4 py-2 bg-white border border-gray-300 rounded-lg hover:bg-gray-50 disabled:bg-gray-100 flex items-center gap-2"
        >
          <RefreshCw size={16} className={refreshing ? 'animate-spin' : ''} />
          Refresh
        </button>
      </div>

      {/* Current Status */}
      {latestReport && severity && (
        <div className={`bg-${severity.color}-50 border-2 border-${severity.color}-200 rounded-lg p-6`}>
          <div className="flex items-start justify-between">
            <div className="flex-1">
              <div className="flex items-center gap-3 mb-2">
                <AlertTriangle
                  size={24}
                  className={`text-${severity.color}-600`}
                />
                <h3 className="text-lg font-semibold">
                  {latestReport.drift_detected ? 'Drift Detected' : 'No Significant Drift'}
                </h3>
              </div>
              <p className="text-sm text-gray-700 mb-4">
                {latestReport.drift_detected
                  ? `Model performance has degraded. ${latestReport.recommended_action}.`
                  : 'Model is performing within expected parameters.'}
              </p>
              <div className="grid grid-cols-3 gap-4">
                <div>
                  <div className="text-xs text-gray-600">Drift Score</div>
                  <div className="text-2xl font-bold">{latestReport.drift_score.toFixed(3)}</div>
                </div>
                <div>
                  <div className="text-xs text-gray-600">Severity</div>
                  <div className={`text-2xl font-bold text-${severity.color}-600 capitalize`}>
                    {severity.level}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-gray-600">Affected Features</div>
                  <div className="text-2xl font-bold">
                    {Object.keys(latestReport.feature_drifts || {}).length}
                  </div>
                </div>
              </div>
            </div>
            <div className={`px-4 py-2 bg-${severity.color}-100 rounded-lg`}>
              <div className="text-xs text-gray-600 mb-1">Recommended Action</div>
              <div className={`text-sm font-semibold text-${severity.color}-700 capitalize`}>
                {latestReport.recommended_action.replace('_', ' ')}
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Drift History */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
          <h3 className="font-semibold mb-4">Drift Score History</h3>
          <ResponsiveContainer width="100%" height={300}>
            <ComposedChart data={reports.slice(0, 20).reverse()}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
              <XAxis
                dataKey="created_at"
                tickFormatter={(date) => formatDate(date)}
                tick={{ fontSize: 11 }}
              />
              <YAxis />
              <Tooltip
                content={({ active, payload }) => {
                  if (active && payload && payload[0]) {
                    const data = payload[0].payload;
                    return (
                      <div className="bg-white p-3 shadow-lg rounded-lg border border-gray-200">
                        <p className="text-xs text-gray-600">
                          {formatDate(data.created_at)}
                        </p>
                        <p className="font-medium mt-1">
                          Score: {data.drift_score.toFixed(3)}
                        </p>
                        <p className="text-sm text-gray-600">
                          Action: {data.recommended_action}
                        </p>
                      </div>
                    );
                  }
                  return null;
                }}
              />
              <ReferenceLine y={0.3} stroke="#f59e0b" strokeDasharray="3 3" label="Warning" />
              <ReferenceLine y={0.5} stroke="#ef4444" strokeDasharray="3 3" label="Critical" />
              <Area
                type="monotone"
                dataKey="drift_score"
                fill="#3b82f6"
                fillOpacity={0.2}
                stroke="#3b82f6"
                strokeWidth={2}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        {/* Feature Drift Details */}
        {latestReport && (
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
            <h3 className="font-semibold mb-4">Feature Drift Breakdown</h3>
            <div className="space-y-3 max-h-[300px] overflow-y-auto">
              {Object.entries(latestReport.feature_drifts || {})
                .sort(([, a], [, b]) => (b as any).drift_score - (a as any).drift_score)
                .slice(0, 10)
                .map(([feature, drift]) => {
                  const driftData = drift as any;
                  const severity = driftSeverity(driftData.drift_score);
                  return (
                    <div key={feature} className="border border-gray-200 rounded-lg p-3">
                      <div className="flex items-center justify-between mb-2">
                        <div className="font-medium text-sm truncate flex-1">{feature}</div>
                        <div className={`px-2 py-1 rounded text-xs font-medium bg-${severity.color}-100 text-${severity.color}-700`}>
                          {severity.level}
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <div className="flex-1 bg-gray-200 rounded-full h-2">
                          <div
                            className={`bg-${severity.color}-500 h-2 rounded-full`}
                            style={{ width: `${Math.min(driftData.drift_score * 100, 100)}%` }}
                          />
                        </div>
                        <div className="text-xs font-medium text-gray-600">
                          {driftData.drift_score.toFixed(3)}
                        </div>
                      </div>
                      {driftData.tests && (
                        <div className="mt-2 text-xs text-gray-600">
                          {driftData.tests.ks && (
                            <div>KS p-value: {driftData.tests.ks.p_value.toFixed(4)}</div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })}
            </div>
          </div>
        )}
      </div>

      {/* Report History */}
      <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
        <h3 className="font-semibold mb-4">Drift Reports</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="bg-gray-50 border-b border-gray-200">
              <tr>
                <th className="px-4 py-3 text-left font-medium text-gray-700">Date</th>
                <th className="px-4 py-3 text-left font-medium text-gray-700">Type</th>
                <th className="px-4 py-3 text-left font-medium text-gray-700">Score</th>
                <th className="px-4 py-3 text-left font-medium text-gray-700">Status</th>
                <th className="px-4 py-3 text-left font-medium text-gray-700">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-200">
              {reports.slice(0, 10).map(report => {
                const severity = driftSeverity(report.drift_score);
                return (
                  <tr
                    key={report.id}
                    tabIndex={0}
                    aria-label={`Report ${report.id} on ${formatDateTime(report.created_at)}`}
                    className="hover:bg-gray-50 cursor-pointer focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    onClick={() => setSelectedReport(report)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedReport(report);
                      }
                    }}
                  >
                    <td className="px-4 py-3">
                      {formatDateTime(report.created_at)}
                    </td>
                    <td className="px-4 py-3 capitalize">{report.drift_type.replace('_', ' ')}</td>
                    <td className="px-4 py-3 font-medium">{report.drift_score.toFixed(3)}</td>
                    <td className="px-4 py-3">
                      <span className={`px-2 py-1 rounded text-xs font-medium bg-${severity.color}-100 text-${severity.color}-700`}>
                        {report.drift_detected ? 'Drift' : 'Normal'}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-xs capitalize">
                      {report.recommended_action.replace('_', ' ')}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// TIME SERIES FORECASTING
// ============================================================================

interface TimeSeriesForecastProps {
  historicalData: Array<{ timestamp: string; value: number }>;
  forecast: TimeSeriesForecast[];
  onReforecast: () => Promise<void>;
}

const TimeSeriesForecast: React.FC<TimeSeriesForecastProps> = ({
  historicalData,
  forecast,
  onReforecast
}) => {
  const [showConfidence, setShowConfidence] = useState(true);
  const [forecasting, setForecasting] = useState(false);

  const combinedData = useMemo(() => {
    return [
      ...historicalData.map(d => ({
        ...d,
        timestamp: new Date(d.timestamp).getTime(),
        type: 'historical'
      })),
      ...forecast.map(f => ({
        timestamp: new Date(f.ds).getTime(),
        value: f.yhat,
        lower: f.yhat_lower,
        upper: f.yhat_upper,
        trend: f.trend,
        type: 'forecast'
      }))
    ].sort((a, b) => a.timestamp - b.timestamp);
  }, [historicalData, forecast]);

  const handleReforecast = async () => {
    setForecasting(true);
    try {
      await onReforecast();
    } finally {
      setForecasting(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-gray-900">Time Series Forecast</h2>
          <p className="text-sm text-gray-600 mt-1">
            Predictive trends and seasonality analysis
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => setShowConfidence(!showConfidence)}
            className="px-4 py-2 bg-white border border-gray-300 rounded-lg hover:bg-gray-50 flex items-center gap-2"
          >
            {showConfidence ? <Eye size={16} /> : <EyeOff size={16} />}
            Confidence Band
          </button>
          <button
            onClick={handleReforecast}
            disabled={forecasting}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-300 flex items-center gap-2"
          >
            <RefreshCw size={16} className={forecasting ? 'animate-spin' : ''} />
            Reforecast
          </button>
        </div>
      </div>

      {/* Forecast Chart */}
      <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
        <ResponsiveContainer width="100%" height={400}>
          <ComposedChart data={combinedData}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis
              dataKey="timestamp"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={(time) => formatDate(time)}
              tick={{ fontSize: 11 }}
            />
            <YAxis />
            <Tooltip
              content={({ active, payload }) => {
                if (active && payload && payload[0]) {
                  const data = payload[0].payload;
                  return (
                    <div className="bg-white p-3 shadow-lg rounded-lg border border-gray-200">
                      <p className="text-xs text-gray-600">
                        {formatDate(data.timestamp)}
                      </p>
                      <p className="font-medium mt-1">
                        {data.type === 'historical' ? 'Actual' : 'Forecast'}: {data.value.toFixed(2)}
                      </p>
                      {data.type === 'forecast' && showConfidence && (
                        <>
                          <p className="text-sm text-gray-600">
                            Upper: {data.upper.toFixed(2)}
                          </p>
                          <p className="text-sm text-gray-600">
                            Lower: {data.lower.toFixed(2)}
                          </p>
                        </>
                      )}
                    </div>
                  );
                }
                return null;
              }}
            />
            <Legend />

            {/* Confidence band */}
            {showConfidence && (
              <Area
                type="monotone"
                dataKey="upper"
                fill="#93c5fd"
                fillOpacity={0.2}
                stroke="none"
                name="Confidence Band"
              />
            )}

            {/* Historical data */}
            <Line
              type="monotone"
              dataKey="value"
              stroke="#3b82f6"
              strokeWidth={2}
              dot={false}
              name="Actual / Forecast"
            />

            {/* Trend */}
            <Line
              type="monotone"
              dataKey="trend"
              stroke="#10b981"
              strokeWidth={1}
              strokeDasharray="5 5"
              dot={false}
              name="Trend"
            />

            {/* Dividing line between historical and forecast */}
            {historicalData.length > 0 && (
              <ReferenceLine
                x={new Date(historicalData[historicalData.length - 1].timestamp).getTime()}
                stroke="#6b7280"
                strokeDasharray="3 3"
                label={{ value: 'Forecast Start', position: 'top' }}
              />
            )}
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      {/* Forecast Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
          <div className="text-sm text-gray-600 mb-1">Next Period Forecast</div>
          <div className="text-2xl font-bold text-gray-900">
            {forecast[0]?.yhat.toFixed(2) || 'N/A'}
          </div>
          <div className="text-xs text-gray-500 mt-1">
            ±{forecast[0] ? ((forecast[0].yhat_upper - forecast[0].yhat_lower) / 2).toFixed(2) : 'N/A'}
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
          <div className="text-sm text-gray-600 mb-1">Trend Direction</div>
          <div className="flex items-center gap-2">
            {forecast.length > 1 && forecast[forecast.length - 1].trend > forecast[0].trend ? (
              <>
                <TrendingUp className="text-green-600" size={24} />
                <span className="text-2xl font-bold text-green-600">Increasing</span>
              </>
            ) : (
              <>
                <TrendingDown className="text-red-600" size={24} />
                <span className="text-2xl font-bold text-red-600">Decreasing</span>
              </>
            )}
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-4">
          <div className="text-sm text-gray-600 mb-1">Forecast Horizon</div>
          <div className="text-2xl font-bold text-gray-900">
            {forecast.length} periods
          </div>
          <div className="text-xs text-gray-500 mt-1">
            {forecast.length > 0 ? formatDate(forecast[forecast.length - 1].ds) : 'N/A'}
          </div>
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// MAIN MONITORING DASHBOARD (Default Export)
// ============================================================================

// Proxy-relative: routes through the Next rewrite (/api/v1/monitoring/* →
// :8001) instead of hitting :8001 directly and tripping CORS.
const API_BASE_URL = '/api/v1';

export default function MLMonitoringDashboard() {
  // State for active view
  const [activeView, setActiveView] = useState<'overview' | 'anomaly' | 'drift' | 'forecast'>('overview');

  // State for data from API
  const [anomalies, setAnomalies] = useState<AnomalyDetection[]>([]);
  const [driftReports, setDriftReports] = useState<DriftReport[]>([]);
  const [historicalData, setHistoricalData] = useState<any[]>([]);
  const [forecast, setForecast] = useState<TimeSeriesForecast[]>([]);
  const [isLoadingAnomalies, setIsLoadingAnomalies] = useState(false);
  const [isLoadingDrift, setIsLoadingDrift] = useState(false);
  const [isLoadingForecast, setIsLoadingForecast] = useState(false);
  const [lastUpdate, setLastUpdate] = useState<Date>(new Date());

  // Fetch anomalies from API
  const fetchAnomalies = useCallback(async () => {
    setIsLoadingAnomalies(true);
    try {
      const response = await fetch(`${API_BASE_URL}/monitoring/anomaly-detection/detect`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${getAccessToken()}`
        },
        body: JSON.stringify({
          n_samples: 100,
          contamination: 0.1
        })
      });

      if (response.ok) {
        const data = await response.json();
        setAnomalies(data.anomalies || []);
      }
    } catch (error) {
      console.error('Error fetching anomalies:', error);
    } finally {
      setIsLoadingAnomalies(false);
    }
  }, []);

  // Transform drift API response to component format
  const transformDriftData = useCallback((apiData: any) => {
    const transformedFeatureDrifts: any = {};

    if (apiData.feature_drifts.psi) {
      Object.entries(apiData.feature_drifts.psi).forEach(([feature, psiValue]) => {
        transformedFeatureDrifts[feature] = {
          drift_score: psiValue as number,
          psi_value: psiValue,
          tests: {}
        };
      });
    }

    if (apiData.feature_drifts.ks) {
      Object.entries(apiData.feature_drifts.ks).forEach(([feature, ksData]: [string, any]) => {
        if (!transformedFeatureDrifts[feature]) {
          transformedFeatureDrifts[feature] = { drift_score: ksData.statistic, tests: {} };
        }
        transformedFeatureDrifts[feature].tests = {
          ks: ksData
        };
      });
    }

    return {
      ...apiData,
      feature_drifts: transformedFeatureDrifts
    };
  }, []);

  // Fetch drift reports from API
  const fetchDriftReports = useCallback(async () => {
    setIsLoadingDrift(true);
    try {
      const response = await fetch(`${API_BASE_URL}/monitoring/drift/detect`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${getAccessToken()}`
        },
        body: JSON.stringify({
          reference_period_days: 30,
          current_period_days: 7,
          threshold: 0.1,
          methods: ['psi', 'ks']
        })
      });

      if (response.ok) {
        const data = await response.json();
        const transformed = transformDriftData(data);
        setDriftReports([transformed]);
      }
    } catch (error) {
      console.error('Error fetching drift reports:', error);
    } finally {
      setIsLoadingDrift(false);
    }
  }, [transformDriftData]);

  // Fetch forecast from API
  const fetchForecast = useCallback(async () => {
    setIsLoadingForecast(true);
    try {
      const response = await fetch(`${API_BASE_URL}/monitoring/forecast/generate`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${getAccessToken()}`
        },
        body: JSON.stringify({
          historical_days: 60,
          forecast_periods: 30,
          confidence_level: 0.95
        })
      });

      if (response.ok) {
        const data = await response.json();
        setHistoricalData(data.historical_data || []);
        setForecast(data.forecast || []);
      }
    } catch (error) {
      console.error('Error fetching forecast:', error);
    } finally {
      setIsLoadingForecast(false);
    }
  }, []);

  // Load all data
  const loadAllData = useCallback(async () => {
    await Promise.all([
      fetchAnomalies(),
      fetchDriftReports(),
      fetchForecast()
    ]);
    setLastUpdate(new Date());
  }, [fetchAnomalies, fetchDriftReports, fetchForecast]);

  // Load data on mount
  useEffect(() => {
    void loadAllData();
  }, [loadAllData]);

  // Handler functions
  const handleResolveAnomaly = async (id: number) => {
    try {
      const response = await fetch(`${API_BASE_URL}/monitoring/anomaly-detection/${id}/resolve`, {
        method: 'POST',
        headers: { Authorization: `Bearer ${getAccessToken()}` }
      });

      if (response.ok) {
        await fetchAnomalies();
      }
    } catch (error) {
      console.error('Error resolving anomaly:', error);
    }
  };

  const handleInvestigateAnomaly = (id: number) => {
    console.log('Investigating anomaly:', id);
    setActiveView('anomaly');
  };

  const handleRefreshDrift = async () => {
    await fetchDriftReports();
    setLastUpdate(new Date());
  };

  const handleReforecast = async () => {
    await fetchForecast();
    setLastUpdate(new Date());
  };

  // Calculate overview stats
  const overviewStats = useMemo(() => {
    const unresolvedAnomalies = anomalies.filter(a => !a.resolved).length;
    const latestDrift = driftReports[0];
    const driftDetected = latestDrift?.drift_detected || false;
    const driftScore = latestDrift?.drift_score || 0;
    const nextForecast = forecast[0]?.yhat || 0;
    const trendDirection = forecast.length > 1 && forecast[forecast.length - 1].trend > forecast[0].trend ? 'up' : 'down';

    return {
      unresolvedAnomalies,
      driftDetected,
      driftScore,
      nextForecast,
      trendDirection
    };
  }, [anomalies, driftReports, forecast]);

  return (
    <div className="min-h-screen bg-gray-50 p-6">
      <div className="max-w-[1800px] mx-auto space-y-6">
        {/* Page Header */}
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold text-gray-900">ML Monitoring Dashboard</h1>
            <p className="text-gray-600 mt-2">
              Comprehensive monitoring of anomaly detection, model drift, and time series forecasting
            </p>
          </div>
          <div className="flex items-center gap-4">
            <div className="text-sm text-gray-600">
              <Clock size={14} className="inline mr-1" />
              Last updated: {lastUpdate.toLocaleTimeString()}
            </div>
            <button
              onClick={loadAllData}
              disabled={isLoadingAnomalies || isLoadingDrift || isLoadingForecast}
              className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:bg-gray-300 flex items-center gap-2"
            >
              <RefreshCw size={16} className={(isLoadingAnomalies || isLoadingDrift || isLoadingForecast) ? 'animate-spin' : ''} />
              Refresh All
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-2">
          <div className="flex gap-2">
            <button
              onClick={() => setActiveView('overview')}
              className={`flex-1 px-4 py-3 rounded-lg font-medium transition-colors flex items-center justify-center gap-2 ${
                activeView === 'overview'
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-50 text-gray-700 hover:bg-gray-100'
              }`}
            >
              <BarChart3 size={18} />
              Overview
            </button>
            <button
              onClick={() => setActiveView('anomaly')}
              className={`flex-1 px-4 py-3 rounded-lg font-medium transition-colors flex items-center justify-center gap-2 ${
                activeView === 'anomaly'
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-50 text-gray-700 hover:bg-gray-100'
              }`}
            >
              <AlertCircle size={18} />
              Anomaly Detection
              {overviewStats.unresolvedAnomalies > 0 && (
                <span className="ml-2 px-2 py-0.5 bg-amber-500 text-white text-xs rounded-full">
                  {overviewStats.unresolvedAnomalies}
                </span>
              )}
            </button>
            <button
              onClick={() => setActiveView('drift')}
              className={`flex-1 px-4 py-3 rounded-lg font-medium transition-colors flex items-center justify-center gap-2 ${
                activeView === 'drift'
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-50 text-gray-700 hover:bg-gray-100'
              }`}
            >
              <Activity size={18} />
              Drift Monitoring
              {overviewStats.driftDetected && (
                <span className="ml-2 px-2 py-0.5 bg-red-500 text-white text-xs rounded-full">!</span>
              )}
            </button>
            <button
              onClick={() => setActiveView('forecast')}
              className={`flex-1 px-4 py-3 rounded-lg font-medium transition-colors flex items-center justify-center gap-2 ${
                activeView === 'forecast'
                  ? 'bg-blue-600 text-white'
                  : 'bg-gray-50 text-gray-700 hover:bg-gray-100'
              }`}
            >
              <TrendingUp size={18} />
              Time Series Forecast
            </button>
          </div>
        </div>

        {/* Overview Tab */}
        {activeView === 'overview' && (
          <div className="space-y-6">
            {/* Key Metrics Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              {/* Anomaly Status */}
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2">
                    <div className="p-2 bg-amber-100 rounded-lg">
                      <AlertCircle className="text-amber-600" size={24} />
                    </div>
                    <h3 className="font-semibold text-gray-900">Anomalies</h3>
                  </div>
                </div>
                <div className="text-3xl font-bold text-gray-900 mb-1">
                  {overviewStats.unresolvedAnomalies}
                </div>
                <p className="text-sm text-gray-600">Unresolved anomalies detected</p>
                <button
                  onClick={() => setActiveView('anomaly')}
                  className="mt-4 w-full px-3 py-2 bg-amber-50 text-amber-700 rounded-lg text-sm font-medium hover:bg-amber-100"
                >
                  View Details
                </button>
              </div>

              {/* Drift Status */}
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2">
                    <div className="p-2 bg-blue-100 rounded-lg">
                      <Activity className="text-blue-600" size={24} />
                    </div>
                    <h3 className="font-semibold text-gray-900">Model Drift</h3>
                  </div>
                </div>
                <div className="text-3xl font-bold text-gray-900 mb-1">
                  {overviewStats.driftScore.toFixed(3)}
                </div>
                <p className="text-sm text-gray-600">
                  {overviewStats.driftDetected ? 'Drift detected' : 'Within parameters'}
                </p>
                <button
                  onClick={() => setActiveView('drift')}
                  className="mt-4 w-full px-3 py-2 bg-blue-50 text-blue-700 rounded-lg text-sm font-medium hover:bg-blue-100"
                >
                  View Details
                </button>
              </div>

              {/* Forecast Status */}
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2">
                    <div className="p-2 bg-green-100 rounded-lg">
                      <TrendingUp className="text-green-600" size={24} />
                    </div>
                    <h3 className="font-semibold text-gray-900">Forecast</h3>
                  </div>
                </div>
                <div className="text-3xl font-bold text-gray-900 mb-1">
                  {overviewStats.nextForecast.toFixed(1)}
                </div>
                <p className="text-sm text-gray-600">Next period prediction</p>
                <button
                  onClick={() => setActiveView('forecast')}
                  className="mt-4 w-full px-3 py-2 bg-green-50 text-green-700 rounded-lg text-sm font-medium hover:bg-green-100"
                >
                  View Details
                </button>
              </div>

              {/* System Health */}
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2">
                    <div className="p-2 bg-purple-100 rounded-lg">
                      <Zap className="text-purple-600" size={24} />
                    </div>
                    <h3 className="font-semibold text-gray-900">Health</h3>
                  </div>
                </div>
                <div className="text-3xl font-bold text-green-600 mb-1">
                  {!overviewStats.driftDetected && overviewStats.unresolvedAnomalies < 5 ? 'Good' : 'Warning'}
                </div>
                <p className="text-sm text-gray-600">Overall system status</p>
                <div className="mt-4 w-full h-2 bg-gray-200 rounded-full overflow-hidden">
                  <div
                    className={`h-full ${!overviewStats.driftDetected && overviewStats.unresolvedAnomalies < 5 ? 'bg-green-500' : 'bg-yellow-500'}`}
                    style={{ width: '85%' }}
                  />
                </div>
              </div>
            </div>

            {/* Quick Insights */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Recent Anomalies */}
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
                <h3 className="font-semibold mb-4 flex items-center gap-2">
                  <AlertCircle size={18} className="text-amber-600" />
                  Recent Anomalies
                </h3>
                <div className="space-y-3">
                  {anomalies.slice(0, 5).map(anomaly => (
                    <div key={anomaly.id} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                      <div className="flex-1">
                        <div className="font-medium text-sm">Anomaly #{anomaly.id}</div>
                        <div className="text-xs text-gray-600">{formatTime(anomaly.timestamp)}</div>
                      </div>
                      <div className="text-right">
                        <div className="font-bold text-amber-600">{anomaly.anomaly_score.toFixed(2)}</div>
                        <div className={`text-xs ${anomaly.resolved ? 'text-green-600' : 'text-gray-600'}`}>
                          {anomaly.resolved ? 'Resolved' : 'Active'}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Trend Forecast */}
              <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
                <h3 className="font-semibold mb-4 flex items-center gap-2">
                  <TrendingUp size={18} className="text-blue-600" />
                  Forecast Trend
                </h3>
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={forecast.slice(0, 10)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                    <XAxis
                      dataKey="ds"
                      tickFormatter={(date) => formatDate(date)}
                      tick={{ fontSize: 11 }}
                    />
                    <YAxis />
                    <Tooltip />
                    <Line
                      type="monotone"
                      dataKey="yhat"
                      stroke="#3b82f6"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="yhat_upper"
                      stroke="#93c5fd"
                      strokeWidth={1}
                      strokeDasharray="3 3"
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="yhat_lower"
                      stroke="#93c5fd"
                      strokeWidth={1}
                      strokeDasharray="3 3"
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {/* Anomaly Detection Tab */}
        {activeView === 'anomaly' && (
          <AnomalyMonitor
            anomalies={anomalies}
            onResolve={handleResolveAnomaly}
            onInvestigate={handleInvestigateAnomaly}
          />
        )}

        {/* Drift Monitoring Tab */}
        {activeView === 'drift' && (
          <DriftMonitoring
            reports={driftReports}
            onRefresh={handleRefreshDrift}
          />
        )}

        {/* Time Series Forecast Tab */}
        {activeView === 'forecast' && (
          <TimeSeriesForecast
            historicalData={historicalData}
            forecast={forecast}
            onReforecast={handleReforecast}
          />
        )}
      </div>
    </div>
  );
}
