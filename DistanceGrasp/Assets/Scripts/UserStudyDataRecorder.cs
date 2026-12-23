using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using Newtonsoft.Json;

// 实验基本信息
[System.Serializable]
public class ExperimentInfo
{
    public string userID;
    public string experimentTimestamp;
    public string sessionType;
    public string sessionName;        // 新增：会话名称
    public int timeLimit;
    public int totalObjects;
    public string prefabFolderName;
}

// 物体初始化信息
[System.Serializable]
public class ObjectInitData
{
    public string objectName;
    public float[] initialPosition = new float[3];  // [x, y, z]
    public float[] initialRotation = new float[4]; // [x, y, z, w]
    
    public ObjectInitData(string name, Vector3 position, Quaternion rotation)
    {
        objectName = name;
        initialPosition[0] = position.x;
        initialPosition[1] = position.y;
        initialPosition[2] = position.z;
        initialRotation[0] = rotation.x;
        initialRotation[1] = rotation.y;
        initialRotation[2] = rotation.z;
        initialRotation[3] = rotation.w;
    }
    
    public ObjectInitData() { }
}

[System.Serializable]
public class GraspResult
{
    public int trialIndex;
    public int packetId;
    public string targetObjectName;
    public string selectedObjectName;
    public string result; // "success", "wrong_object", "timeout"
    public float duration;
    public DateTime timestamp;
    public bool isSuccessful;
    public int graspCount;
    public object gestureData; // 可以存储手势数据对象
    
    // 新增：分数信息
    public Dictionary<string, float> gestureScores;
    public Dictionary<string, float> positionScores;
    public Dictionary<string, float> finalScores;
}

public class UserStudyDataRecorder : MonoBehaviour
{
    private ExperimentInfo experimentInfo;
    private List<ObjectInitData> objectInitDataList = new List<ObjectInitData>();
    private List<GraspResult> graspResultList = new List<GraspResult>();
    
    public static UserStudyDataRecorder Instance { get; private set; }
    
    private void Awake()
    {
        if (Instance == null)
        {
            Instance = this;
            DontDestroyOnLoad(gameObject);
        }
        else
        {
            Destroy(gameObject);
        }
    }
    
    // 初始化实验信息
    public void InitializeExperiment(string userID, string sessionType, int timeLimit, string prefabFolderName, string sessionName = "")
    {
        experimentInfo = new ExperimentInfo
        {
            userID = userID,
            experimentTimestamp = DateTime.Now.ToString("yyyyMMdd_HHmmss"),
            sessionType = sessionType,
            timeLimit = timeLimit,
            prefabFolderName = prefabFolderName,
            sessionName = string.IsNullOrEmpty(sessionName) ? prefabFolderName : sessionName
        };
    }
    
    // 记录物体初始化信息
    public void RecordObjectInitialization(GameObject[] objects)
    {
        objectInitDataList.Clear();
        experimentInfo.totalObjects = objects.Length;
        
        for (int i = 0; i < objects.Length; i++)
        {
            if (objects[i] != null)
            {
                var objectData = new ObjectInitData(
                    objects[i].name,
                    objects[i].transform.position,
                    objects[i].transform.rotation
                );
                objectInitDataList.Add(objectData);
                Debug.Log($"Recorded object {i + 1}: {objects[i].name} at {objects[i].transform.position}");
            }
            else
            {
                Debug.LogWarning($"Object at index {i} is null");
            }
        }
        
        Debug.Log($"Recorded {objectInitDataList.Count} objects initialization data");
    }
    

    /// <summary>
    /// 记录抓取结果（包含分数信息）
    /// </summary>
    public void RecordGraspResult(int trialIndex, int packetId, string selectedObjectName, string result, float duration,
                                 int graspCount = 0, 
                                 Dictionary<string, float> gestureScores = null, 
                                 Dictionary<string, float> positionScores = null, 
                                 Dictionary<string, float> finalScores = null)
    {
        var graspResult = new GraspResult
        {
            trialIndex = trialIndex,
            packetId = packetId,
            targetObjectName = GetTargetObjectNameForTrial(trialIndex),
            selectedObjectName = selectedObjectName,
            result = result,
            duration = duration,
            timestamp = DateTime.Now,
            isSuccessful = result == "success",
            graspCount = graspCount,
            // gestureData = gestureData
        };
        
        // 记录分数信息
        graspResult.gestureScores = new Dictionary<string, float>(gestureScores);
        graspResult.positionScores = new Dictionary<string, float>(positionScores);
        graspResult.finalScores = new Dictionary<string, float>(finalScores);
        
        graspResultList.Add(graspResult);
        Debug.Log($"Recorded grasp result: {result} for packetId: {packetId}, trialIndex: {trialIndex}");
    }
    
    /// <summary>
    /// 记录手势关节位置和3个分数到指定的trial中，关联对应的packetId，并直接保存到JSON文件
    /// </summary>
    public void RecordGestureAndScoresToCurrentTrial(int trialIndex, int packetId, Dictionary<string, float> positionScores, 
                                                   Dictionary<string, float> gestureScores, Dictionary<string, float> finalScores, object gestureData)
    {
        // 直接保存到JSON文件，使用简化的文件夹结构
        string folderPath = $"../user_study_data/{experimentInfo.userID}/{experimentInfo.sessionName}/{experimentInfo.sessionType}/record_continual_data/{trialIndex}/";
        Directory.CreateDirectory(folderPath);
        
        string fileName = $"{packetId}.json";
        string filePath = Path.Combine(folderPath, fileName);
        
        var dataToSave = new
        {
            trialIndex = trialIndex,
            packetId = packetId,
            timestamp = DateTime.Now,
            gestureData = CreateSerializableGestureData(gestureData),
            gestureScores = gestureScores,
            positionScores = positionScores,
            finalScores = finalScores
        };

        string json = JsonConvert.SerializeObject(dataToSave, Formatting.Indented);
        File.WriteAllText(filePath, json);
        
        Debug.Log($"Data saved to: {filePath}");
    }
    
    // 清空 Trial 数据（开始新的 session 时调用）
    public void ClearTrialData()
    {
        graspResultList.Clear();
        Debug.Log("Cleared trial data for new session");
    }
    

    
    // 保存数据到文件
    public void SaveDataToFiles()
    {
        // 创建简化的文件夹结构：{participant_name}/{session_name}/{session_type}/
        string folderPath = $"../user_study_data/{experimentInfo.userID}/{experimentInfo.sessionName}/{experimentInfo.sessionType}/";
        Directory.CreateDirectory(folderPath);
        
        // 保存实验基本信息
        SaveExperimentInfo(folderPath);
        
        // 保存物体初始化信息
        SaveObjectInitData(folderPath);
        
        // 保存抓取结果数据
        SaveGraspResultData(folderPath);
        
        Debug.Log($"Data saved to: {folderPath}");
    }
    
    private void SaveExperimentInfo(string folderPath)
    {
        string filePath = Path.Combine(folderPath, "ExperimentInfo.json");
        var settings = new JsonSerializerSettings
        {
            ReferenceLoopHandling = ReferenceLoopHandling.Ignore,
            Formatting = Formatting.Indented
        };
        string json = JsonConvert.SerializeObject(experimentInfo, settings);
        File.WriteAllText(filePath, json);
    }
    
    private void SaveObjectInitData(string folderPath)
    {
        string filePath = Path.Combine(folderPath, "ObjectInitData.json");
        string json = JsonConvert.SerializeObject(objectInitDataList, Formatting.Indented);
        File.WriteAllText(filePath, json);
    }
    
    private void SaveGraspResultData(string folderPath)
    {
        string filePath = Path.Combine(folderPath, "GraspResults.json");
        string json = JsonConvert.SerializeObject(graspResultList, Formatting.Indented);
        File.WriteAllText(filePath, json);
    }
    
    /// <summary>
    /// 获取指定trial的目标物体名称
    /// </summary>
    private string GetTargetObjectNameForTrial(int trialIndex)
    {
        // 从objectInitDataList中获取对应索引的物体名称
        if (trialIndex >= 0 && trialIndex < objectInitDataList.Count)
        {
            return objectInitDataList[trialIndex].objectName;
        }
        return "";
    }

    /// <summary>
    /// 创建可序列化的手势数据结构
    /// </summary>
    private object CreateSerializableGestureData(object gestureData)
    {
        if (gestureData == null) return null;
        
        // 如果是TelemetryMessage类型，转换为可序列化的结构
        if (gestureData.GetType().Name == "TelemetryMessage")
        {
            try
            {
                // 使用反射获取TelemetryMessage的属性
                var type = gestureData.GetType();
                var packetIdx = type.GetField("packetIdx")?.GetValue(gestureData);
                var rootPosition = type.GetField("rootPosition")?.GetValue(gestureData);
                var jointPositions = type.GetField("jointPositions")?.GetValue(gestureData);
                var objectStates = type.GetField("objectStates")?.GetValue(gestureData);
                
                // 创建可序列化的结构，只包含位置信息，不包含旋转
                return new
                {
                    packetIdx = packetIdx,
                    rootPosition = ConvertVector3ToArray(rootPosition),
                    jointPositions = ConvertVector3ArrayToArray(jointPositions),
                    objectCount = objectStates != null ? ((Array)objectStates).Length : 0
                };
            }
            catch (System.Exception e)
            {
                Debug.LogWarning($"Failed to serialize TelemetryMessage: {e.Message}");
                return new { error = "Failed to serialize gesture data" };
            }
        }
        
        // 如果不是TelemetryMessage，尝试直接序列化
        return gestureData;
    }

    private float[] ConvertVector3ToArray(object vector3Obj)
    {
        if (vector3Obj == null) return new float[3];
        var vector3 = (Vector3)vector3Obj;
        return new float[] { vector3.x, vector3.y, vector3.z };
    }

    private float[][] ConvertVector3ArrayToArray(object jointPositionsObj)
    {
        if (jointPositionsObj == null) return new float[0][];
        var jointPositions = (Vector3[])jointPositionsObj;
        float[][] result = new float[jointPositions.Length][];
        for (int i = 0; i < jointPositions.Length; i++)
        {
            result[i] = new float[] { jointPositions[i].x, jointPositions[i].y, jointPositions[i].z };
        }
        return result;
    }
}