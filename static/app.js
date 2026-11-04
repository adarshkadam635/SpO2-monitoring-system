'use strict';
const $ = id => document.getElementById(id);
let statusData, latest, history = [], timer = null, busy = false, beatCount = 0, firstBeat = 0, lastBeat = 0;
const paced = new Set(['102','104','107','217']);
const percent = value => (value * 100).toFixed(1) + '%';
async function api(url, options) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || 'Request failed');
  return body;
}
function error(message) { $('error').textContent = message; $('error').hidden = !message; }
function stopReplay() {
  clearTimeout(timer); timer = null;
  $('replay').textContent = 'Start recorded replay'; $('replay').setAttribute('aria-pressed','false');
}
function cell(row, value, className) {
  const td = document.createElement('td'); td.textContent = value;
  if (className) td.className = className;
  row.append(td);
}
function display(result) {
  latest = result;
  $('classification').textContent = result.prediction;
  $('classification').className = 'metric-value ' + result.prediction.toLowerCase();
  $('classification-detail').textContent = 'CNN + LSTM · research prediction';
  if (result.input_type === 'image') $('classification-detail').textContent = 'Digitized image · experimental prediction';
  $('probability').textContent = (result.abnormal_probability * 100).toFixed(1);
  const samples = result.samples, lo = Math.min(...samples), hi = Math.max(...samples);
  const path = samples.map((y,i) => `${i ? 'L' : 'M'}${(i*1000/(samples.length-1)).toFixed(2)},${(235-(y-lo)/(hi-lo||1)*210).toFixed(2)}`).join(' ');
  $('trace').setAttribute('d',path); $('waveform-empty').style.display = 'none';
  $('waveform').setAttribute('aria-label', `Two-second ECG window. Model classification ${result.prediction}. Abnormal score ${percent(result.abnormal_probability)}.`);
  $('source-badge').textContent = result.record === 'Upload' ? 'UPLOADED WINDOW' : 'RECORDED DATA';
  $('signal-caption').textContent = result.record === 'Upload' ? 'Uploaded ECG · 720 samples' : `Record ${result.record} · beat ${result.beat} · ${result.time_seconds.toFixed(2)} s into recording`;
  if (result.input_type === 'image') {
    $('source-badge').textContent = 'DIGITIZED IMAGE';
    $('signal-caption').textContent = 'Image trace · 720 estimated samples · 2 seconds';
  }
  $('image-warning').textContent = result.warning || '';
  $('image-warning').hidden = !result.warning;
  $('amplitude-caption').textContent = result.input_type === 'image' ? 'Digitized trace · relative amplitude' : 'Lead 1 · original digital amplitude';
  $('reference').textContent = result.actual || 'Unannotated';
  $('reference').className = 'reference-value ' + (result.actual || '').toLowerCase();
  $('reference-detail').textContent = result.annotation ? `Dataset symbol: ${result.annotation} · ${result.actual === result.prediction ? 'Agrees with' : 'Differs from'} model classification.` : 'No reference annotation supplied with this window.';
  $('export').disabled = false;
  history.unshift({...result, timestamp: new Date().toISOString()});
  history = history.slice(0,100);
  $('activity-count').textContent = `${history.length} WINDOWS`;
  $('activity-body').replaceChildren();
  history.forEach(item => {
    const row = document.createElement('tr');
    cell(row,new Date(item.timestamp).toLocaleTimeString());
    cell(row,item.record === 'Upload' ? 'Uploaded ECG' : `Record ${item.record}`);
    cell(row,item.beat ?? '—'); cell(row,item.prediction,item.prediction.toLowerCase());
    cell(row,percent(item.abnormal_probability)); cell(row,item.actual || '—');
    $('activity-body').append(row);
  });
}
function setBusy(value) {
  const hasRecords = Boolean(statusData?.records.some(record => !paced.has(record)));
  busy = value; $('analyze').disabled = value || !statusData?.model_ready || !hasRecords;
  $('replay').disabled = value || !statusData?.model_ready || !hasRecords;
  $('record').disabled = value || !hasRecords; $('beat').disabled = value || !hasRecords; $('upload').disabled = value || !statusData?.model_ready;
  $('image-duration').disabled = value;
  $('image-upload').disabled = value || !statusData?.model_ready;
  $('upload-image-button').disabled = value || !statusData?.model_ready;
  $('upload-image-button').textContent = value ? 'Analyzing…' : 'Upload ECG image';
  $('analyze').innerHTML = value ? 'Analyzing…' : 'Analyze window <span>→</span>';
}
async function analyze() {
  if (busy) return;
  const beat = Number($('beat').value);
  if (!Number.isInteger(beat) || beat < firstBeat || beat > lastBeat) {
    error(`Choose a whole beat index from ${firstBeat} to ${lastBeat}.`); stopReplay(); return;
  }
  setBusy(true); error('');
  try { display(await api(`/api/record/${$('record').value}/beat/${beat}`)); }
  catch (e) { error(e.message); stopReplay(); }
  finally { setBusy(false); }
}
async function selectRecord() {
  stopReplay(); error(''); setBusy(true);
  try {
    const data = await api(`/api/record/${$('record').value}`);
    beatCount = data.beats;
    firstBeat = data.first_beat; lastBeat = data.last_beat;
    $('beat').value = firstBeat; $('beat').min = firstBeat; $('beat').max = lastBeat;
    $('beat-count').textContent = (data.eligible_beats ?? data.beats).toLocaleString();
  } catch(e) { error(e.message); }
  finally { setBusy(false); }
}
async function replayStep() {
  await analyze();
  if ($('replay').getAttribute('aria-pressed') !== 'true') return;
  if (Number($('beat').value) + 1 > lastBeat) { stopReplay(); return; }
  timer = setTimeout(() => { $('beat').value = Number($('beat').value) + 1; replayStep(); },2000);
}
$('analyze').addEventListener('click',() => { stopReplay(); analyze(); });
$('record').addEventListener('change',selectRecord);
$('beat').addEventListener('change',stopReplay);
$('replay').addEventListener('click',() => {
  if ($('replay').getAttribute('aria-pressed') === 'true') { stopReplay(); return; }
  $('replay').textContent = 'Pause recorded replay'; $('replay').setAttribute('aria-pressed','true'); replayStep();
});
document.addEventListener('visibilitychange',() => { if (document.hidden) stopReplay(); });
$('upload-image-button').addEventListener('click', () => {
  if (!$('image-duration').checked) {
    error('Confirm the image contains one cropped 2-second ECG trace before uploading.');
    $('image-duration').focus();
    return;
  }
  error('');
  $('image-upload').click();
});
async function handleUpload(event) {
  stopReplay(); const file = event.target.files[0]; if (!file) return;
  error(''); setBusy(true);
  try {
    const isImage = /\.(png|jpe?g|webp)$/i.test(file.name) || file.type.startsWith('image/');
    if (isImage) {
      const limit = statusData.image_max_bytes || 8*1024*1024;
      if (file.size > limit) throw new Error(`Image must be at most ${limit / 1024 / 1024} MB.`);
      if (!$('image-duration').checked) throw new Error('Confirm the image contains one cropped 2-second ECG trace before uploading.');
      const body = new FormData();
      body.append('image', file); body.append('duration_seconds', '2');
      display(await api('/api/analyze-image', {method:'POST', body}));
    } else {
      if (file.size > 256*1024) throw new Error('JSON file must be smaller than 256 KB.');
      const body = JSON.parse(await file.text());
      display(await api('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}));
    }
  } catch(e) { error(e.message); }
  finally { event.target.value = ''; setBusy(false); }
}
$('upload').addEventListener('change', handleUpload);
$('image-upload').addEventListener('change', handleUpload);
$('export').addEventListener('click',() => {
  if (!latest) return;
  const blob = new Blob([JSON.stringify({analysis:latest,model:statusData.report,session:history},null,2)],{type:'application/json'});
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = 'pulse-analysis.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
});
document.querySelectorAll('nav a').forEach(link => link.addEventListener('click',() => {
  document.querySelectorAll('nav a').forEach(item => item.classList.remove('active')); link.classList.add('active');
}));
async function init() {
  try {
    statusData = await api('/api/status');
    $('image-help').textContent = $('image-help').textContent.replace('8 MB', `${statusData.image_max_bytes / 1024 / 1024 || 8} MB`);
    $('record').replaceChildren();
    statusData.records.filter(rec => !paced.has(rec)).forEach(rec => {
      const option = document.createElement('option'); option.value=rec; option.textContent=`Recording ${rec}`; $('record').append(option);
    });
    $('model-state').textContent = statusData.model_ready ? 'CNN + LSTM READY' : 'TRAINING REQUIRED';
    if (statusData.report) {
      const report = statusData.report, metrics = report.metrics;
      $('f1').textContent=percent(metrics.f1); $('recall').textContent=percent(metrics.recall); $('balanced').textContent=percent(metrics.balanced_accuracy);
      const target = $('training-details'); target.replaceChildren();
      const text = document.createElement('p');
      text.textContent=`${report.architecture} · ${report.epochs} epochs · trained ${new Date(report.trained_at).toLocaleString()}. Test accuracy: ${percent(metrics.accuracy)}. Precision: ${percent(metrics.precision)}. ROC AUC: ${metrics.roc_auc.toFixed(3)}.`;
      target.append(text);
      Object.entries(report.partitions).forEach(([name,partition]) => {
        const p = document.createElement('p'); p.textContent=`${name}: ${partition.windows.toLocaleString()} windows · records ${partition.records.join(', ')}`; target.append(p);
      });
      const table = document.createElement('table'), head=document.createElement('tr');
      ['Actual / predicted','Normal','Abnormal'].forEach(value => cell(head,value)); table.append(head);
      metrics.confusion_matrix.forEach((values,i) => { const row=document.createElement('tr'); cell(row,i===0?'Normal':'Abnormal'); values.forEach(v=>cell(row,v)); table.append(row); }); target.append(table);
      const note=document.createElement('p'); note.textContent=report.limitations; target.append(note);
    }
    if (!$('record').options.length) {
      $('record').append(new Option('Local recordings unavailable', '', true, true));
      $('record').options[0].disabled = true;
      // Uploads remain usable without the local-only recording archive.
      setBusy(false);
      ['record', 'beat', 'analyze', 'replay'].forEach(id => $(id).disabled = true);
      $('beat-count').textContent = '0';
      $('signal-caption').textContent = 'Upload an ECG image or JSON window to analyze';
      if (!statusData.model_ready) error('Deployment model is missing. Export the model before deploying.');
      return;
    }
    await selectRecord(); $('replay').disabled = !statusData.model_ready;
    if (statusData.model_ready) await analyze();
    else error('Train the model first: .venv\\Scripts\\python train.py. Refresh this page after training.');
  } catch(e) { error(e.message); }
}
init();
