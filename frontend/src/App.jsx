import { useEffect, useState, useRef, useMemo } from 'react';
import ForceGraph2D from 'react-force-graph-2d';
import { BarChart, Bar, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from 'recharts';

function App() {
  const [data, setData] = useState(null);
  const graphRef = useRef();

  useEffect(() => {
    const ws = new WebSocket('ws://localhost:8000/ws');
    
    ws.onmessage = (event) => {
      const parsed = JSON.parse(event.data);
      setData(parsed);
    };

    return () => ws.close();
  }, []);

  // Process Graph Data
  const graphData = useMemo(() => {
    if (!data || !data.adj_matrix) return { nodes: [], links: [] };
    const nodes = Array.from({ length: 10 }, (_, i) => ({ id: i, name: `LOB Level ${i + 1}` }));
    const links = [];
    for (let i = 0; i < 10; i++) {
      for (let j = 0; j < 10; j++) {
        if (i !== j && Math.abs(data.adj_matrix[i][j]) > 0.5) {
          links.push({ source: i, target: j, value: Math.abs(data.adj_matrix[i][j]) });
        }
      }
    }
    return { nodes, links };
  }, [data]);

  // Process Metrics for Chart
  const metricsData = useMemo(() => {
    if (!data || !data.metrics) return [];
    return Object.entries(data.metrics).map(([name, m]) => ({
      name,
      Recall: m.recall,
      F1: m.f1
    }));
  }, [data]);

  if (!data) {
    return <div className="min-h-screen bg-black text-green-500 flex items-center justify-center text-2xl">CONNECTING TO STOCK EXCHANGE TERMINAL...</div>;
  }

  // Parse LOB Data (40 features: 10 levels * 4 values)
  // Ask Price, Ask Vol, Bid Price, Bid Vol
  const lobRows = [];
  for(let i=0; i<10; i++) {
    lobRows.push({
      level: i+1,
      ask_p: data.lob_data[i*4]?.toFixed(4),
      ask_v: data.lob_data[i*4 + 1]?.toFixed(4),
      bid_p: data.lob_data[i*4 + 2]?.toFixed(4),
      bid_v: data.lob_data[i*4 + 3]?.toFixed(4),
    })
  }

  return (
    <div className="min-h-screen bg-black text-white p-4 font-mono select-none">
      <div className="border-b border-gray-700 pb-2 mb-4 flex justify-between items-center">
        <h1 className="text-2xl font-bold text-blue-400">FI-2010 MICRO-MARKET INFERENCE TERMINAL</h1>
        <div className={`px-4 py-1 rounded ${data.label === 1 ? 'bg-red-600' : 'bg-green-600'} font-bold`}>
          ACTUAL MARKET STATE: {data.label === 1 ? 'VOLATILITY (CRASH)' : 'STABLE'}
        </div>
      </div>

      <div className="grid grid-cols-12 gap-4 h-[85vh]">
        
        {/* LEFT COLUMN: LOB & PREDICTIONS */}
        <div className="col-span-3 flex flex-col gap-4">
          <div className="border border-gray-700 bg-gray-900 p-2 flex-grow overflow-auto">
            <h2 className="text-sm text-gray-400 mb-2 border-b border-gray-700 pb-1">LIVE LOB FEED (Normalized)</h2>
            <table className="w-full text-xs text-right">
              <thead>
                <tr className="text-gray-500">
                  <th className="text-left">LVL</th>
                  <th className="text-red-400">ASK P</th>
                  <th className="text-red-400">ASK V</th>
                  <th className="text-green-400">BID P</th>
                  <th className="text-green-400">BID V</th>
                </tr>
              </thead>
              <tbody>
                {lobRows.map((row) => (
                  <tr key={row.level} className="border-b border-gray-800">
                    <td className="text-left text-gray-500">{row.level}</td>
                    <td className="text-red-300">{row.ask_p}</td>
                    <td className="text-red-200">{row.ask_v}</td>
                    <td className="text-green-300">{row.bid_p}</td>
                    <td className="text-green-200">{row.bid_v}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="border border-gray-700 bg-gray-900 p-2 h-1/3">
            <h2 className="text-sm text-gray-400 mb-2 border-b border-gray-700 pb-1">MODEL PREDICTIONS</h2>
            <div className="grid grid-cols-2 gap-2">
              {Object.entries(data.predictions).map(([name, pred]) => (
                <div key={name} className="flex flex-col items-center justify-center p-2 border border-gray-800 rounded bg-black">
                  <span className="text-xs text-gray-400 mb-1">{name}</span>
                  <div className={`w-full text-center text-xs py-1 rounded font-bold ${pred === 1 ? 'bg-red-600 text-white animate-pulse' : 'bg-green-900 text-green-300'}`}>
                    {pred === 1 ? 'CRASH' : 'STABLE'}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* CENTER COLUMN: GNN SPIDERWEB */}
        <div className="col-span-6 border border-gray-700 bg-gray-900 flex flex-col relative overflow-hidden">
            <h2 className="text-sm text-gray-400 p-2 border-b border-gray-700 absolute top-0 left-0 w-full z-10 bg-gray-900/80">
              GNN DYNAMIC SPATIAL TOPOLOGY (Pearson r &gt; 0.5)
            </h2>
            <div className="flex-grow pt-10 flex items-center justify-center">
              <ForceGraph2D
                ref={graphRef}
                width={800}
                height={600}
                graphData={graphData}
                nodeAutoColorBy="id"
                nodeRelSize={8}
                linkWidth={link => link.value * 5}
                linkColor={() => 'rgba(100, 200, 255, 0.6)'}
                backgroundColor="#111827"
                enableZoomPanInteraction={false}
              />
            </div>
        </div>

        {/* RIGHT COLUMN: METRICS */}
        <div className="col-span-3 border border-gray-700 bg-gray-900 p-2 flex flex-col">
          <h2 className="text-sm text-gray-400 mb-2 border-b border-gray-700 pb-1">LIVE SCOREBOARD</h2>
          <div className="flex-grow">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metricsData} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                <XAxis type="number" domain={[0, 100]} stroke="#4b5563" />
                <YAxis dataKey="name" type="category" stroke="#4b5563" width={80} tick={{fontSize: 10}}/>
                <Tooltip contentStyle={{backgroundColor: '#000', border: '1px solid #374151'}} />
                <Legend wrapperStyle={{fontSize: '12px'}}/>
                <Bar dataKey="Recall" fill="#f87171" name="Recall (Catch Rate)" />
                <Bar dataKey="F1" fill="#60a5fa" name="F1-Score" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

      </div>
    </div>
  );
}

export default App;
