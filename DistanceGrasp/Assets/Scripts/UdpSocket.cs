using UnityEngine;
using System;
using System.Net;
using System.Net.Sockets;
using System.Threading;

public class UdpSocket : MonoBehaviour
{
    [HideInInspector] public bool isTxStarted = false;

    [SerializeField] string IP = "127.0.0.1";
    [SerializeField] int rxPort = 20001;
    [SerializeField] int txPort = 20002;

    UdpClient client;
    IPEndPoint remoteEndPoint;
    Thread receiveThread;

    ActionReceiver receiver;

    void Awake()
    {
        // Create remote endpoint (to Matlab) 
        remoteEndPoint = new IPEndPoint(IPAddress.Parse(IP), txPort);

        // Create local client
        client = new UdpClient(rxPort);

        // local endpoint define (where messages are received)
        // Create a new thread for reception of incoming messages
        receiver = FindObjectOfType<ActionReceiver>();
        if (receiver == null)
        {
            Debug.LogError("[UdpSocket] ActionReceiver not found!");
        }
        else
        {
            Debug.Log("[UdpSocket] ActionReceiver found successfully");
        }
        
        receiveThread = new Thread(new ThreadStart(ReceiveData));
        receiveThread.IsBackground = true;
        receiveThread.Start();
        
        Debug.Log($"[UdpSocket] UDP Socket initialized - Listening on port {rxPort}, sending to {IP}:{txPort}");
        Debug.Log($"[UdpSocket] Make sure Python server is running and listening on port {txPort}");
        Debug.Log($"[UdpSocket] Python should send responses to port {rxPort}");
    }

    public void SendData(byte[] data)
    {
        try
        {
            client.Send(data, data.Length, remoteEndPoint);
        }
        catch (Exception err)
        {
            Debug.LogWarning(err.ToString());
        }
    }

    // Receive data, update packets received
    private void ReceiveData()
    {
        Debug.Log("[UdpSocket] Receive thread started, waiting for data...");
        
        if (receiver == null) 
        {
            Debug.LogError("[UdpSocket] Receiver is not assigned.");
            return;
        }
        
        while (true)
        {
            try
            {
                IPEndPoint anyIP = new IPEndPoint(IPAddress.Any, 0);
                byte[] data = client.Receive(ref anyIP);
                
                Debug.Log($"[UdpSocket] SUCCESS: Received {data.Length} bytes from {anyIP.Address}:{anyIP.Port}");
                Debug.Log($"[UdpSocket] Data preview: {System.Text.Encoding.UTF8.GetString(data, 0, Math.Min(data.Length, 50))}...");
                
                receiver.interactor.IsGestureProbability = true;
                receiver.GetMostProbableObjIdx(data);
            }
            catch (SocketException ex)
            {
                if (ex.SocketErrorCode == SocketError.WouldBlock || ex.SocketErrorCode == SocketError.IOPending)
                {
                    receiver.interactor.IsGestureProbability = false;
                    // 减少日志频率，避免刷屏
                    if (DateTime.Now.Millisecond % 1000 < 100) // 大约每100ms打印一次
                    {
                        Debug.Log("[UdpSocket] No data received at this time (WouldBlock/IOPending)");
                    }
                }
                else
                {
                    Debug.LogError($"[UdpSocket] SocketException: {ex.Message}");
                }
            }
            catch (Exception ex)
            {
                Debug.LogError($"[UdpSocket] Unexpected error in receive thread: {ex.Message}");
            }
        }
    }


    //Prevent crashes - close clients and threads properly!
    void OnDisable()
    {
        if (receiveThread != null)
            receiveThread.Abort();

        client.Close();
    }

}