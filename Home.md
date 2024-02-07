Welcome to the COmputer-Vision-with-Yolo8 wiki!

     from ultralytics import YOLO
      # Load the pre-trained YOLOv8 model
     model = YOLO('yolov8n.pt')  # Ensure 'yolov8n.pt' is the correct path to your model

      # Specify the path to your image
     image_path = 'FighterJets1.png'  # Update this path to your image


     model.conf = 0.25 
      # Perform detection on the image
     results = model(image_path)


     #if results:
     #    print(type(results[0]))
     #    print(results[0])



     # Accessing predictions for the first image (assuming single image inference)
     # Each prediction includes (x1, y1, x2, y2, confidence, class_id)
     detections = results[0]

     print(type(results))

<img width="1017" alt="Screen Shot 2024-02-07 at 11 17 10 AM" src="https://github.com/mousavibehnam85/COmputer-Vision-with-Yolo8/assets/154640858/9b5b2876-b26a-46d5-9f6d-011984f5b5c0">

     if results:
          print(type(results[0]))
<img width="1019" alt="Screen Shot 2024-02-07 at 11 17 48 AM" src="https://github.com/mousavibehnam85/COmputer-Vision-with-Yolo8/assets/154640858/47e3af64-9287-4663-9c20-84b3316a769e">

      print("Top Predictions:")
      for i, result in enumerate(results[:4]):  # Iterate through the first 4 Results objects
          if hasattr(result, 'boxes') and result.boxes:  # Check if the result has 'boxes' and they are not empty
               # It's assumed that 'result.boxes.conf' and 'result.boxes.cls' hold confidence scores and class IDs respectively
               confidences = result.boxes.conf.cpu().numpy()  # Move confidence scores to CPU and convert to NumPy array
               class_ids = result.boxes.cls.cpu().numpy()  # Move class IDs to CPU and convert to NumPy array
        
               for j, box in enumerate(result.boxes.xyxy[:4]):  # Iterate through the first 4 boxes in 'xyxy' format
                   x1, y1, x2, y2 = box.cpu().numpy()  # Convert box coordinates to CPU and NumPy array for easy handling
                   conf = confidences[j]  # Get confidence score for the current box
                   class_id = int(class_ids[j])  # Get class ID for the current box
                   class_name = result.names[class_id] if hasattr(result, 'names') else "Unknown"  # Get class name using class ID

                   print(f"Detection {j+1}: {class_name}, Confidence: {conf:.2f}")
           else:
                print(f"{i+1}: No detection")
<img width="1020" alt="Screen Shot 2024-02-07 at 11 19 01 AM" src="https://github.com/mousavibehnam85/COmputer-Vision-with-Yolo8/assets/154640858/798e9901-75ee-450e-a931-35c521db7705">


      import cv2  # Import OpenCV at the beginning of your script

      # Load the image using OpenCV before performing detection 
      image = cv2.imread(image_path)

      # Inside your loop, after extracting each detection's information:
      for j, box in enumerate(result.boxes.xyxy[:4]):
           # Your existing code to extract and print detection info

           # Convert bounding box coordinates to integers
           x1, y1, x2, y2 = map(int, box.cpu().numpy())

           # Draw the bounding box on the image--  BGR (Blue, Green, Red) and thickness of the line
           cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)

           # Prepare label text with class name and confidence
           label = f"{class_name}: {conf:.2f}"

           # Put label text above the bounding box
           cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

      # After the loop, display the image with bounding boxes and annotations
      cv2.imshow("Detection",image)
      key = cv2.waitKey(0)  # Wait indefinitely for a key press

      # Check if the escape key (key code 27) was pressed
      if key == 27:
          
<img width="1202" alt="Screen Shot 2024-02-07 at 11 20 53 AM" src="https://github.com/mousavibehnam85/COmputer-Vision-with-Yolo8/assets/154640858/f751d485-7519-4647-a12d-95d581d4ced1">
 cv2.destroyAllWindows()  # Close all OpenCV windows
