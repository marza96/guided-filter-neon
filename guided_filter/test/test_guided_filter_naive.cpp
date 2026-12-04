#include <opencv2/opencv.hpp>
#include <gtest/gtest.h>

#include <guided_filter_naive.hpp>
#include <common.hpp>


TEST(GuidedFilterNaive, RescalingTestNaive) {
    cv::Mat test_image{cv::Mat::ones(10, 10, CV_32F)};
    cv::Mat reference_image{cv::Mat::ones(10, 10, CV_32F)};
    Configuration config{2, 1e-15}; 

    cv::copyMakeBorder(test_image, test_image, config.guide_size + 3, config.guide_size + 3, config.guide_size + 3, config.guide_size + 3, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::copyMakeBorder(reference_image, reference_image, config.guide_size + 3, config.guide_size + 3, config.guide_size + 3, config.guide_size + 3, cv::BORDER_CONSTANT, cv::Scalar(0));

    cv::filter2D(
        test_image, test_image, -1, 
        cv::Mat::ones(5, 5, CV_32F), cv::Point(-1, -1), 
        0, cv::BORDER_CONSTANT);

    rescale(test_image, config);
    
    for (int i = config.guide_size + 3; i < test_image.rows - config.guide_size - 3; i++)
    {
        for (int j = config.guide_size + 3; j < test_image.cols - config.guide_size - 3; j++)
        {
            EXPECT_EQ(test_image.at<float>(i, j), reference_image.at<float>(i, j));
        }
    }
}

TEST(GuidedFilterNaive, GuidedFilterTestNaive) {
    int SIZE = 10;
    cv::Mat test_input{cv::Mat::zeros(SIZE, SIZE, CV_32F)};
    cv::Mat test_guide{cv::Mat::zeros(SIZE, SIZE, CV_32F)};
    cv::Mat test_output{cv::Mat::zeros(SIZE, SIZE, CV_32F)};
    Configuration config{4, 1e-7}; 

    for (int i = 0; i < test_input.rows; i++)
    {
        for (int j = 0; j < test_input.cols; j++)
        {
            test_input.at<float>(i, j) = float(i + j);
            test_guide.at<float>(i, j) = 0.5 * float(i + j) - 1.0;
        }
    }

    guided_filter(test_input, test_guide, test_output, config);
    
    for (int i = config.guide_size + 3; i < test_input.rows - config.guide_size + 3; i++)
    {
        for (int j = config.guide_size + 3; j < test_input.cols - config.guide_size + 3; j++)
        {
            EXPECT_NEAR(test_output.at<float>(i, j), test_input.at<float>(i, j), 1e-6);
        }
    }
}


struct WindowCenter_ {
    int x;
    int y;
};
using WindowCenter = WindowCenter_;


class GuidedFilterNaiveP : public testing::TestWithParam<WindowCenter> {};


TEST_P(GuidedFilterNaiveP, GetMeanTestNaive) { 
    int SIZE = 50;
    cv::Mat test_image{cv::Mat::ones(SIZE, SIZE, CV_32F)};
    Configuration config{4, 1e-15}; 

    WindowCenter center = GetParam();

    float mean = get_mean(center.x, center.y, test_image, config);

    EXPECT_EQ(mean, 1);
}


TEST_P(GuidedFilterNaiveP, FitWindow) {
    int SIZE = 50;
    cv::Mat test_input{cv::Mat::ones(SIZE, SIZE, CV_32F)};
    cv::Mat test_guide{cv::Mat::ones(SIZE, SIZE, CV_32F)};
    cv::Mat test_output{cv::Mat::zeros(SIZE, SIZE, CV_32F)};

    Configuration config{4, 1e-10}; 

    for (int i = 0; i < SIZE; i++) {
        for (int j = 0; j < SIZE; j++) {
            test_input.at<float>(i, j) = float(i + j);
            test_guide.at<float>(i, j) = 0.5 * float(i + j) - 1.0;
        }
    }

    cv::Mat test_input_guide = test_input.mul(test_guide);
    cv::Mat test_guide_guide = test_guide.mul(test_guide);

    WindowCenter center = GetParam();
    
    fit_window(center.x, center.y, test_input, test_guide, test_output, test_guide_guide, test_input_guide, config);
    
    int start_row = std::max(center.x - config.guide_size, config.guide_size + 3);
    int start_col = std::max(center.y - config.guide_size, config.guide_size + 3);
    int end_row = std::min(center.x + config.guide_size, test_output.rows - config.guide_size - 4);
    int end_col = std::min(center.y + config.guide_size, test_output.cols - config.guide_size - 4);

    for (int i = start_row; i <= end_row; i++) {
        for (int j = start_col; j <= end_col; j++) {
            EXPECT_EQ(test_output.at<float>(i, j), test_input.at<float>(i, j));
        }
    }
}


INSTANTIATE_TEST_SUITE_P(
    WindowTestsParametrized,
    GuidedFilterNaiveP,
    testing::Values(
        WindowCenter{11, 11},
        WindowCenter{9, 9}
    )
);
