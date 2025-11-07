import os
import zipfile

def create_zip(project_dir='.', output_zip='project_sample.zip', num_videos=10):
    # Define the videos directory
    videos_dir = os.path.join(project_dir, 'ASL_Citizen', 'videos')
    
    # Check if videos directory exists
    if not os.path.isdir(videos_dir):
        print(f'Error: {videos_dir} does not exist')
        return

    # Get the first 10 .mp4 files from videos_dir
    video_files = [f for f in os.listdir(videos_dir) if f.lower().endswith('.mp4')]
    video_files.sort()  # Sort alphabetically
    selected_videos = video_files[:num_videos]

    # Create the zip file
    with zipfile.ZipFile(output_zip, 'w') as zipf:
        # Add selected videos
        for video in selected_videos:
            video_path = os.path.join(videos_dir, video)
            arcname = os.path.join('ASL_Citizen', 'videos', video)
            zipf.write(video_path, arcname=arcname)
            print(f'Added {arcname} to {output_zip}')

        # Add all .py files from the project directory (top-level only)
        for file in os.listdir(project_dir):
            if file.lower().endswith('.py'):
                file_path = os.path.join(project_dir, file)
                arcname = file  # Keep it flat, no subdirectories
                zipf.write(file_path, arcname=arcname)
                print(f'Added {arcname} to {output_zip}')

    print(f'Created {output_zip} with {len(selected_videos)} videos and .py files')

if __name__ == '__main__':
    create_zip()