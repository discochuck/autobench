$ErrorActionPreference='Continue'
$keys=@('\Processor(_Total)\% Processor Time','\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Write Bytes/sec','\PhysicalDisk(_Total)\% Disk Time','\GPU Engine(*)\Utilization Percentage','\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage','\GPU Process Memory(*)\Dedicated Usage','\Process(*)\% Processor Time','\Process(*)\ID Process','\Process(*)\IO Data Bytes/sec')
$logical=[Environment]::ProcessorCount
function peak($items,[string]$key,[int]$n) { @($items | Sort-Object -Property $key -Descending | Select-Object -First $n) }
$rowsEmitted=0
Get-Counter -Counter $keys -SampleInterval SAMPLEINTERVAL -MaxSamples SAMPLECOUNT -ErrorAction SilentlyContinue | ForEach-Object {
  $rowsEmitted++
  $samples=$_.CounterSamples
  $byPath=@{}
  $processIds=@{}
  $gpu=@(); $memory=@(); $procCpu=@(); $procIo=@(); $adapter=@()
  foreach($i in $samples){
    $v=[double]$i.CookedValue
    if($i.Status -gt 1 -or [double]::IsNaN($v) -or [double]::IsInfinity($v)){continue}
    $p=$i.Path.ToLowerInvariant()
    if($p.EndsWith('\id process')){$processIds[$i.InstanceName]=[int]$v}
    elseif($p -match 'processor\(_total\)|physicaldisk\(_total\)'){$byPath[$p.Substring($p.LastIndexOf('\')+1)]=$v}
    elseif($p.Contains('gpu engine(') -and $v -ge 0.1){
       $m=[regex]::Match($i.InstanceName,'pid_(\d+).*engtype_(.+)$')
       if($m.Success){$procId=[int]$m.Groups[1].Value;$gpu+=@{pid=$procId;name=(Get-Process -Id $procId -ErrorAction SilentlyContinue).ProcessName;engine=$m.Groups[2].Value;pct=[math]::Round($v,2)}}
    }elseif($p.Contains('gpu adapter memory(')){$adapter+=@{adapter=$i.InstanceName;kind=$p.Substring($p.LastIndexOf('\')+1);mib=[math]::Round($v/1MB,1)}}
    elseif($p.Contains('gpu process memory(') -and $v -ge 64MB){
       $m=[regex]::Match($i.InstanceName,'pid_(\d+)'); if($m.Success){$procId=[int]$m.Groups[1].Value;$memory+=@{pid=$procId;name=(Get-Process -Id $procId -ErrorAction SilentlyContinue).ProcessName;mib=[math]::Round($v/1MB,1)}}
    }elseif($p.Contains('\process(') -and $i.InstanceName -notin @('idle','_total')){
      if($p.EndsWith('\% processor time') -and $v/$logical -ge 0.1){$procCpu+=@{name=$i.InstanceName;pct=[math]::Round($v/$logical,2)}}
      if($p.EndsWith('\io data bytes/sec') -and $v -ge 128KB){$procIo+=@{name=$i.InstanceName;mib_s=[math]::Round($v/1MB,2)}}
    }
  }
  foreach($item in @($procCpu)+@($procIo)){$item['pid']=$processIds[$item.name]}
  [ordered]@{time=$_.Timestamp.ToUniversalTime().ToString('o');computer=$env:COMPUTERNAME;logical_cpus=$logical;cpu_pct=$byPath['% processor time'];disk_read_mib_s=$byPath['disk read bytes/sec']/1MB;disk_write_mib_s=$byPath['disk write bytes/sec']/1MB;disk_pct=$byPath['% disk time'];adapter_memory=$adapter;gpu=@($gpu|Sort-Object {$_['pct']} -Descending|Select-Object -First 14);gpu_memory=@($memory|Sort-Object {$_['mib']} -Descending|Select-Object -First 10);cpu=@($procCpu|Sort-Object {$_['pct']} -Descending|Select-Object -First 10);io=@($procIo|Sort-Object {$_['mib_s']} -Descending|Select-Object -First 8);counter_count=@($samples).Count} | ConvertTo-Json -Depth 6 -Compress
}

if ($rowsEmitted -eq SAMPLECOUNT) { exit 0 }
exit 1
